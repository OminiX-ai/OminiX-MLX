import Accelerate
import AVFoundation
import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import VideoToolbox

/// Zero-copy Dual-ANE CoreML Neural 2x Super-Resolution (`SPAN-2x`) + Apple Silicon Hardware
/// Optical-Flow 2x Frame Interpolation (`VTFrameProcessor` / `VTFrameRateConversionConfiguration`)
/// + Single-Pass Hardware VideoToolbox H.264 + 44.1 kHz Stereo AAC Muxer for MAGI-2.
///
/// Key quality guarantees:
/// 1. When both 2x interpolation AND Dual-ANE `SPAN-2x` are enabled, optical-flow 2x interpolation
///    runs FIRST at native LR resolution (`lrW x lrH`, `.quality`), and ALL even+odd frames then
///    pass through the exact same `SPAN-2x` upscaler — eliminating the 12.5 Hz even/odd `-21%`
///    sharpness strobing caused by warping post-SR frames.
/// 2. Fast strided L1 scene-cut detection skips optical-flow warping across hard shot cuts
///    (duplicating the outgoing frame cleanly and resetting sequential flow state on the next pair),
///    eliminating double-exposure ghosting frames on multi-shot videos.
///
/// Usage:
///   ane_sr_mux_44k <video.rgb> <audio.wav> <out.mp4> <lr_w> <lr_h> <in_fps> \
///     [--ane-model <path.mlmodelc|none>] [--interp 1|2] [--out-width W] [--out-height H] [--workers 4]

guard CommandLine.arguments.count >= 7 else {
    fputs("Usage: ane_sr_mux_44k <video.rgb> <audio.wav> <out.mp4> <lr_w> <lr_h> <in_fps> [--ane-model path|none] [--interp 1|2] [--out-width W] [--out-height H] [--workers 4]\n", stderr)
    exit(1)
}

let rgbPath = CommandLine.arguments[1]
let wavPath = CommandLine.arguments[2]
let outPath = CommandLine.arguments[3]
let lrW = Int(CommandLine.arguments[4])!
let lrH = Int(CommandLine.arguments[5])!
let inFps = Double(CommandLine.arguments[6])!

var aneModelPath: String? = nil
var interpFactor = 1
var reqOutW: Int? = nil
var reqOutH: Int? = nil
var numWorkers = 4
var sceneCutThresh: Double = 18.0

var ai = 7
while ai < CommandLine.arguments.count {
    switch CommandLine.arguments[ai] {
    case "--ane-model":
        ai += 1
        let v = CommandLine.arguments[ai]
        if v != "none" && !v.isEmpty { aneModelPath = v }
    case "--interp":
        ai += 1
        interpFactor = max(1, Int(CommandLine.arguments[ai])!)
    case "--out-width":
        ai += 1
        reqOutW = Int(CommandLine.arguments[ai])
    case "--out-height":
        ai += 1
        reqOutH = Int(CommandLine.arguments[ai])
    case "--workers":
        ai += 1
        numWorkers = max(1, Int(CommandLine.arguments[ai])!)
    case "--scene-cut-thresh":
        ai += 1
        sceneCutThresh = Double(CommandLine.arguments[ai]) ?? 18.0
    default:
        fputs("Unknown arg: \(CommandLine.arguments[ai])\n", stderr)
        exit(2)
    }
    ai += 1
}

let useAne = (aneModelPath != nil)
let srW = useAne ? lrW * 2 : lrW
let srH = useAne ? lrH * 2 : lrH
let outW = reqOutW ?? srW
let outH = reqOutH ?? srH
let needScale = (outW != srW || outH != srH)
let outFps = inFps * Double(interpFactor)
let timescale: Int32 = 1000
let tTotal0 = CFAbsoluteTimeGetCurrent()

let rgbData = try Data(contentsOf: URL(fileURLWithPath: rgbPath), options: .mappedIfSafe)
let frameBytes = lrW * lrH * 3
let numInFrames = rgbData.count / frameBytes
guard numInFrames > 0 else {
    fputs("Empty video.rgb\n", stderr)
    exit(1)
}
let numOutFrames = (interpFactor > 1) ? (numInFrames * interpFactor) : numInFrames

func makePool(width: Int, height: Int, pixelFormat: OSType = kCVPixelFormatType_32BGRA, minCount: Int) -> CVPixelBufferPool {
    var poolOpt: CVPixelBufferPool?
    let poolAttrs: [String: Any] = [
        kCVPixelBufferPoolMinimumBufferCountKey as String: minCount,
    ]
    let bufAttrs: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: pixelFormat,
        kCVPixelBufferWidthKey as String: width,
        kCVPixelBufferHeightKey as String: height,
        kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        kCVPixelBufferMetalCompatibilityKey as String: true,
    ]
    CVPixelBufferPoolCreate(kCFAllocatorDefault, poolAttrs as CFDictionary, bufAttrs as CFDictionary, &poolOpt)
    return poolOpt!
}

func scaleBGRA(src: CVPixelBuffer, dstPool: CVPixelBufferPool, srcW: Int, srcH: Int, dstW: Int, dstH: Int) -> CVPixelBuffer {
    var dstOpt: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, dstPool, &dstOpt)
    let dst = dstOpt!
    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    var srcV = vImage_Buffer(
        data: CVPixelBufferGetBaseAddress(src)!,
        height: vImagePixelCount(srcH),
        width: vImagePixelCount(srcW),
        rowBytes: CVPixelBufferGetBytesPerRow(src)
    )
    var dstV = vImage_Buffer(
        data: CVPixelBufferGetBaseAddress(dst)!,
        height: vImagePixelCount(dstH),
        width: vImagePixelCount(dstW),
        rowBytes: CVPixelBufferGetBytesPerRow(dst)
    )
    vImageScale_ARGB8888(&srcV, &dstV, nil, vImage_Flags(kvImageHighQualityResampling))
    CVPixelBufferUnlockBaseAddress(dst, [])
    CVPixelBufferUnlockBaseAddress(src, .readOnly)
    return dst
}

func copyBGRA(_ src: CVPixelBuffer, intoPool pool: CVPixelBufferPool, height: Int) -> CVPixelBuffer {
    var dstOpt: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstOpt)
    let dst = dstOpt!
    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    let srcPtr = CVPixelBufferGetBaseAddress(src)!
    let dstPtr = CVPixelBufferGetBaseAddress(dst)!
    let srcStride = CVPixelBufferGetBytesPerRow(src)
    let dstStride = CVPixelBufferGetBytesPerRow(dst)
    if srcStride == dstStride {
        memcpy(dstPtr, srcPtr, srcStride * height)
    } else {
        let copyBytes = min(srcStride, dstStride)
        for y in 0..<height {
            memcpy(dstPtr.advanced(by: y * dstStride), srcPtr.advanced(by: y * srcStride), copyBytes)
        }
    }
    CVPixelBufferUnlockBaseAddress(dst, [])
    CVPixelBufferUnlockBaseAddress(src, .readOnly)
    return dst
}

/// Fast strided L1 mean absolute pixel difference (`0..255`) between two BGRA frames for hard scene-cut detection.
func meanL1DiffBGRA(_ a: CVPixelBuffer, _ b: CVPixelBuffer, width: Int, height: Int) -> Double {
    CVPixelBufferLockBaseAddress(a, .readOnly)
    CVPixelBufferLockBaseAddress(b, .readOnly)
    defer {
        CVPixelBufferUnlockBaseAddress(b, .readOnly)
        CVPixelBufferUnlockBaseAddress(a, .readOnly)
    }
    let pa = CVPixelBufferGetBaseAddress(a)!.assumingMemoryBound(to: UInt8.self)
    let pb = CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to: UInt8.self)
    let sa = CVPixelBufferGetBytesPerRow(a)
    let sb = CVPixelBufferGetBytesPerRow(b)
    let stepY = max(1, height / 64)
    let stepX = max(1, width / 96)
    var sum: Int64 = 0
    var count: Int64 = 0
    var y = 0
    while y < height {
        let rowA = pa.advanced(by: y * sa)
        let rowB = pb.advanced(by: y * sb)
        var x = 0
        while x < width {
            let off = x * 4
            sum += Int64(abs(Int(rowA[off]) - Int(rowB[off])))
            sum += Int64(abs(Int(rowA[off + 1]) - Int(rowB[off + 1])))
            sum += Int64(abs(Int(rowA[off + 2]) - Int(rowB[off + 2])))
            count += 3
            x += stepX
        }
        y += stepY
    }
    return count > 0 ? Double(sum) / Double(count) : 0.0
}

// 1. Optional Dual-ANE CoreML model loading (CPU + Neural Engine ONLY, 0% Metal GPU contention!)
var loadedModels: [MLModel] = []
var loadMs = 0.0
if let modelPath = aneModelPath {
    let tLoad0 = CFAbsoluteTimeGetCurrent()
    let modelURL = URL(fileURLWithPath: modelPath)
    let modelDir = modelURL.deletingLastPathComponent()
    let modelStem = modelURL.deletingPathExtension().lastPathComponent
    let fm = FileManager.default
    var workerURLs: [URL] = []
    workerURLs.reserveCapacity(numWorkers)
    for wIdx in 0..<numWorkers {
        if wIdx == 0 {
            workerURLs.append(modelURL)
        } else {
            let sib = modelDir.appendingPathComponent("\(modelStem)_die\(wIdx).mlmodelc")
            if !fm.fileExists(atPath: sib.path) {
                try? fm.copyItem(at: modelURL, to: sib)
            }
            workerURLs.append(fm.fileExists(atPath: sib.path) ? sib : modelURL)
        }
    }
    var models = Array<MLModel?>(repeating: nil, count: numWorkers)
    var loadErr: Error? = nil
    let loadLock = NSLock()
    let loadGroup = DispatchGroup()
    for wIdx in 0..<numWorkers {
        loadGroup.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            defer { loadGroup.leave() }
            do {
                let cfg = MLModelConfiguration()
                cfg.computeUnits = .cpuAndNeuralEngine
                let m = try MLModel(contentsOf: workerURLs[wIdx], configuration: cfg)
                loadLock.lock()
                models[wIdx] = m
                loadLock.unlock()
            } catch {
                loadLock.lock()
                loadErr = error
                loadLock.unlock()
            }
        }
    }
    loadGroup.wait()
    if let err = loadErr {
        fputs("Failed to load CoreML ANE models: \(err)\n", stderr)
        exit(1)
    }
    loadedModels = models.map { $0! }
    loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
}

// Always run VTFrameProcessor optical-flow interpolation at native LR resolution (`lrW x lrH`)
// BEFORE Dual-ANE `SPAN-2x` super-resolution so even and odd frames receive identical SR sharpening!
let maxInFlight = max(12, numWorkers * 3)
let inPool = makePool(width: lrW, height: lrH, minCount: maxInFlight + 8)
let halfPool = (interpFactor > 1)
    ? makePool(width: lrW, height: lrH, pixelFormat: kCVPixelFormatType_64RGBAHalf, minCount: 6)
    : inPool
let srPool = useAne ? makePool(width: srW, height: srH, minCount: maxInFlight + 4) : inPool
let outPool = needScale ? makePool(width: outW, height: outH, minCount: maxInFlight + 4) : srPool

var vtTransferOpt: VTPixelTransferSession?
if interpFactor > 1 {
    VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &vtTransferOpt)
}
let vtTransfer = vtTransferOpt

// 2. Single-pass hardware AVAssetWriter (H.264 + 44.1 kHz Stereo AAC)
let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.removeItem(at: outURL)

let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
writer.shouldOptimizeForNetworkUse = true

let videoBitrate = (outW >= 1600) ? 20_000_000 : ((outW >= 1200) ? 16_000_000 : 14_000_000)
let videoSettings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: outW,
    AVVideoHeightKey: outH,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: videoBitrate,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoAllowFrameReorderingKey: false,
    ],
]
let vInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
vInput.expectsMediaDataInRealTime = false

let pbAttrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: outW,
    kCVPixelBufferHeightKey as String: outH,
    kCVPixelBufferIOSurfacePropertiesKey as String: [:],
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vInput, sourcePixelBufferAttributes: pbAttrs)
writer.add(vInput)

var aReader: AVAssetReader? = nil
var aReaderOut: AVAssetReaderTrackOutput? = nil
var aInput: AVAssetWriterInput? = nil
if FileManager.default.fileExists(atPath: wavPath) {
    let aAsset = AVURLAsset(url: URL(fileURLWithPath: wavPath))
    if let aTrack = aAsset.tracks(withMediaType: .audio).first {
        let reader = try AVAssetReader(asset: aAsset)
        let pcmSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        let out = AVAssetReaderTrackOutput(track: aTrack, outputSettings: pcmSettings)
        reader.add(out)
        let aacSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVNumberOfChannelsKey: 2,
            AVSampleRateKey: 44_100,
            AVEncoderBitRateKey: 192_000,
        ]
        let inp = AVAssetWriterInput(mediaType: .audio, outputSettings: aacSettings)
        inp.expectsMediaDataInRealTime = false
        if writer.canAdd(inp) {
            writer.add(inp)
            aReader = reader
            aReaderOut = out
            aInput = inp
        }
    }
}

guard writer.startWriting() else {
    fputs("startWriting failed: \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}
writer.startSession(atSourceTime: .zero)

let ioGroup = DispatchGroup()
if let reader = aReader, let rOut = aReaderOut, let aInp = aInput {
    reader.startReading()
    ioGroup.enter()
    let audioQueue = DispatchQueue(label: "ominix.magi2.ane.audio")
    let maxDurMs = Int64((Double(numOutFrames) * Double(timescale) / outFps).rounded())
    let maxDur = CMTime(value: maxDurMs, timescale: timescale)
    aInp.requestMediaDataWhenReady(on: audioQueue) {
        while aInp.isReadyForMoreMediaData {
            if let sb = rOut.copyNextSampleBuffer() {
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                if CMTimeCompare(pts, maxDur) >= 0 {
                    aInp.markAsFinished()
                    reader.cancelReading()
                    ioGroup.leave()
                    return
                }
                aInp.append(sb)
            } else {
                aInp.markAsFinished()
                ioGroup.leave()
                return
            }
        }
    }
}

// 3. Hardware Optical-Flow 2x Frame Rate Converter at LR resolution (quality prioritization = .quality)
var vtProc: Any? = nil
if interpFactor > 1 {
    if #available(macOS 15.4, *) {
        if let cfg = VTFrameRateConversionConfiguration(
            frameWidth: lrW,
            frameHeight: lrH,
            usePrecomputedFlow: false,
            qualityPrioritization: .quality,
            revision: .revision1
        ) {
            let p = VTFrameProcessor()
            do {
                try p.startSession(configuration: cfg)
                vtProc = p
            } catch {
                fputs("warn: VTFrameProcessor startSession failed (\(error)); falling back to linear blend\n", stderr)
            }
        }
    }
}

func appendFrame(_ pb: CVPixelBuffer, outIdx: Int) {
    while !vInput.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.001)
    }
    let ptsMs = Int64((Double(outIdx) * Double(timescale) / outFps).rounded())
    let pts = CMTime(value: ptsMs, timescale: timescale)
    adaptor.append(pb, withPresentationTime: pts)
}

func toRGBAHalf(_ bgra: CVPixelBuffer) -> CVPixelBuffer? {
    guard let xfer = vtTransfer else { return nil }
    var dstOpt: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, halfPool, &dstOpt)
    guard let dst = dstOpt else { return nil }
    let st = VTPixelTransferSessionTransferImage(xfer, from: bgra, to: dst)
    return (st == noErr) ? dst : nil
}

func fromRGBAHalf(_ halfPB: CVPixelBuffer, into dstBGRA: CVPixelBuffer) -> Bool {
    guard let xfer = vtTransfer else { return false }
    return VTPixelTransferSessionTransferImage(xfer, from: halfPB, to: dstBGRA) == noErr
}

func synthesizeMidpointLR(
    prevHalf: CVPixelBuffer?,
    nextHalf: CVPixelBuffer?,
    prev: CVPixelBuffer,
    next: CVPixelBuffer,
    prevOutIdx: Int,
    nextOutIdx: Int,
    midOutIdx: Int,
    resetFlow: Bool
) -> (CVPixelBuffer, Bool) {
    // Hard scene-cut detection: never optical-flow warp across shot boundaries!
    let l1 = meanL1DiffBGRA(prev, next, width: lrW, height: lrH)
    if l1 >= sceneCutThresh {
        return (copyBGRA(prev, intoPool: inPool, height: lrH), true)
    }

    var midOpt: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, inPool, &midOpt)
    let midPB = midOpt!

    if #available(macOS 15.4, *),
       let proc = vtProc as? VTFrameProcessor,
       let p0h = prevHalf,
       let p1h = nextHalf {
        var midHalfOpt: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, halfPool, &midHalfOpt)
        if let midHalf = midHalfOpt {
            let t0 = CMTime(value: Int64((Double(prevOutIdx) * Double(timescale) / outFps).rounded()), timescale: timescale)
            let t1 = CMTime(value: Int64((Double(nextOutIdx) * Double(timescale) / outFps).rounded()), timescale: timescale)
            let tm = CMTime(value: Int64((Double(midOutIdx) * Double(timescale) / outFps).rounded()), timescale: timescale)
            let mode: VTFrameRateConversionParameters.SubmissionMode = resetFlow ? .random : .sequential
            if let f0 = VTFrameProcessorFrame(buffer: p0h, presentationTimeStamp: t0),
               let f1 = VTFrameProcessorFrame(buffer: p1h, presentationTimeStamp: t1),
               let fm = VTFrameProcessorFrame(buffer: midHalf, presentationTimeStamp: tm),
               let params = VTFrameRateConversionParameters(
                   sourceFrame: f0,
                   nextFrame: f1,
                   opticalFlow: nil,
                   interpolationPhase: [0.5],
                   submissionMode: mode,
                   destinationFrames: [fm]
               ) {
                let sem = DispatchSemaphore(value: 0)
                var procErr: Error? = nil
                proc.process(parameters: params) { _, err in
                    procErr = err
                    sem.signal()
                }
                sem.wait()
                if procErr == nil && fromRGBAHalf(midHalf, into: midPB) {
                    return (midPB, false)
                }
                if let e = procErr {
                    fputs("warn: VTFrameProcessor frame \(midOutIdx) failed (\(e)); using blend fallback\n", stderr)
                }
            }
        }
    }
    // Fallback: fast 50/50 BGRA average if VTFrameProcessor unavailable
    CVPixelBufferLockBaseAddress(prev, .readOnly)
    CVPixelBufferLockBaseAddress(next, .readOnly)
    CVPixelBufferLockBaseAddress(midPB, [])
    let p0 = CVPixelBufferGetBaseAddress(prev)!.assumingMemoryBound(to: UInt8.self)
    let p1 = CVPixelBufferGetBaseAddress(next)!.assumingMemoryBound(to: UInt8.self)
    let pm = CVPixelBufferGetBaseAddress(midPB)!.assumingMemoryBound(to: UInt8.self)
    let nBytes = CVPixelBufferGetBytesPerRow(midPB) * lrH
    for i in 0..<nBytes {
        pm[i] = UInt8((UInt16(p0[i]) + UInt16(p1[i])) >> 1)
    }
    CVPixelBufferUnlockBaseAddress(midPB, [])
    CVPixelBufferUnlockBaseAddress(next, .readOnly)
    CVPixelBufferUnlockBaseAddress(prev, .readOnly)
    return (midPB, false)
}

func makeLRBGRA(basePtr: UnsafePointer<UInt8>, fIdx: Int) -> CVPixelBuffer {
    var inPBOpt: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, inPool, &inPBOpt)
    let inPB = inPBOpt!
    CVPixelBufferLockBaseAddress(inPB, [])
    let dstBase = CVPixelBufferGetBaseAddress(inPB)!
    let dstStride = CVPixelBufferGetBytesPerRow(inPB)
    let srcFrame = UnsafeMutableRawPointer(mutating: basePtr.advanced(by: fIdx * frameBytes))
    var srcV = vImage_Buffer(
        data: srcFrame,
        height: vImagePixelCount(lrH),
        width: vImagePixelCount(lrW),
        rowBytes: lrW * 3
    )
    var dstV = vImage_Buffer(
        data: dstBase,
        height: vImagePixelCount(lrH),
        width: vImagePixelCount(lrW),
        rowBytes: dstStride
    )
    vImageConvert_RGB888toBGRA8888(&srcV, nil, 255, &dstV, false, vImage_Flags(kvImageNoFlags))
    CVPixelBufferUnlockBaseAddress(inPB, [])
    return inPB
}

// 4. Stage 1 (LR Interp with scene-cut detection) -> Stage 2 (Concurrent Dual-ANE SPAN-2x SR) -> VideoToolbox!
let tRun0 = CFAbsoluteTimeGetCurrent()
var sceneCutsDetected = 0

rgbData.withUnsafeBytes { rawBuf in
    let basePtr = rawBuf.bindMemory(to: UInt8.self).baseAddress!

    if !useAne && !needScale {
        // Fast path (e.g. native 720p): no ANE SR or scale needed -> stream directly to AVAssetWriter!
        var prevPB: CVPixelBuffer? = nil
        var prevHalfPB: CVPixelBuffer? = nil
        var outIdx = 0
        var resetFlow = true
        for fIdx in 0..<numInFrames {
            let curPB = makeLRBGRA(basePtr: basePtr, fIdx: fIdx)
            if interpFactor == 2 {
                let curHalfPB = toRGBAHalf(curPB)
                if let prev = prevPB {
                    let (midPB, wasCut) = synthesizeMidpointLR(
                        prevHalf: prevHalfPB,
                        nextHalf: curHalfPB,
                        prev: prev,
                        next: curPB,
                        prevOutIdx: outIdx - 1,
                        nextOutIdx: outIdx + 1,
                        midOutIdx: outIdx,
                        resetFlow: resetFlow
                    )
                    if wasCut { sceneCutsDetected += 1 }
                    resetFlow = wasCut
                    appendFrame(midPB, outIdx: outIdx)
                    outIdx += 1
                }
                appendFrame(curPB, outIdx: outIdx)
                outIdx += 1
                prevPB = curPB
                prevHalfPB = curHalfPB
            } else {
                appendFrame(curPB, outIdx: outIdx)
                outIdx += 1
            }
        }
        if interpFactor == 2, let last = prevPB {
            appendFrame(last, outIdx: outIdx)
            outIdx += 1
        }
    } else {
        // Pipelined LR Interp Producer -> Concurrent Dual-ANE SPAN-2x Workers -> Ordered AVAssetWriter Consumer!
        // Ensures BOTH even and odd frames receive identical SPAN-2x sharpening (zero 12.5Hz sharpness strobing!).
        let queueCond = NSCondition()
        var pendingLR: [(Int, CVPixelBuffer)] = []
        var lrDone = false

        let readyCond = NSCondition()
        var readyOut: [Int: CVPixelBuffer] = [:]
        var workerError: Error? = nil

        let inFlightSem = DispatchSemaphore(value: maxInFlight)
        let workerGroup = DispatchGroup()

        let activeWorkers = useAne ? numWorkers : min(2, numWorkers)
        for wIdx in 0..<activeWorkers {
            workerGroup.enter()
            let modelOpt: MLModel? = useAne ? loadedModels[wIdx] : nil
            DispatchQueue.global(qos: .userInitiated).async {
                defer { workerGroup.leave() }
                while true {
                    queueCond.lock()
                    while pendingLR.isEmpty && !lrDone {
                        queueCond.wait()
                    }
                    if pendingLR.isEmpty && lrDone {
                        queueCond.unlock()
                        return
                    }
                    let (oIdx, lrPB) = pendingLR.removeFirst()
                    queueCond.unlock()

                    autoreleasepool {
                        do {
                            var srPB = lrPB
                            if let model = modelOpt {
                                var outPBOpt: CVPixelBuffer?
                                CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, srPool, &outPBOpt)
                                let outPB = outPBOpt!
                                let opts = MLPredictionOptions()
                                opts.outputBackings = ["output_image": outPB]
                                let feat = try MLDictionaryFeatureProvider(dictionary: [
                                    "input_image": MLFeatureValue(pixelBuffer: lrPB)
                                ])
                                let out = try model.prediction(from: feat, options: opts)
                                srPB = out.featureValue(for: "output_image")?.imageBufferValue ?? outPB
                            }
                            let finalPB = needScale
                                ? scaleBGRA(src: srPB, dstPool: outPool, srcW: srW, srcH: srH, dstW: outW, dstH: outH)
                                : srPB
                            readyCond.lock()
                            readyOut[oIdx] = finalPB
                            readyCond.broadcast()
                            readyCond.unlock()
                        } catch {
                            readyCond.lock()
                            workerError = error
                            readyCond.broadcast()
                            readyCond.unlock()
                        }
                    }
                }
            }
        }

        // Background LR producer (runs VTFrameProcessor sequentially at LR resolution, pushing bounded in-flight frames)
        let lrGroup = DispatchGroup()
        lrGroup.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            defer {
                queueCond.lock()
                lrDone = true
                queueCond.broadcast()
                queueCond.unlock()
                lrGroup.leave()
            }
            var prevPB: CVPixelBuffer? = nil
            var prevHalfPB: CVPixelBuffer? = nil
            var outIdx = 0
            var resetFlow = true

            func enqueueLR(_ pb: CVPixelBuffer) {
                inFlightSem.wait()
                queueCond.lock()
                pendingLR.append((outIdx, pb))
                outIdx += 1
                queueCond.signal()
                queueCond.unlock()
            }

            for fIdx in 0..<numInFrames {
                let curPB = makeLRBGRA(basePtr: basePtr, fIdx: fIdx)
                if interpFactor == 2 {
                    let curHalfPB = toRGBAHalf(curPB)
                    if let prev = prevPB {
                        let (midPB, wasCut) = synthesizeMidpointLR(
                            prevHalf: prevHalfPB,
                            nextHalf: curHalfPB,
                            prev: prev,
                            next: curPB,
                            prevOutIdx: outIdx - 1,
                            nextOutIdx: outIdx + 1,
                            midOutIdx: outIdx,
                            resetFlow: resetFlow
                        )
                        if wasCut { sceneCutsDetected += 1 }
                        resetFlow = wasCut
                        enqueueLR(midPB)
                    }
                    enqueueLR(curPB)
                    prevPB = curPB
                    prevHalfPB = curHalfPB
                } else {
                    enqueueLR(curPB)
                }
            }
            if interpFactor == 2, let last = prevPB {
                enqueueLR(copyBGRA(last, intoPool: inPool, height: lrH))
            }
        }

        // Ordered AVAssetWriter consumer
        for oIdx in 0..<numOutFrames {
            readyCond.lock()
            while readyOut[oIdx] == nil && workerError == nil {
                readyCond.wait()
            }
            if let err = workerError {
                readyCond.unlock()
                fputs("ANE worker failed: \(err)\n", stderr)
                exit(1)
            }
            let pb = readyOut.removeValue(forKey: oIdx)!
            readyCond.unlock()
            appendFrame(pb, outIdx: oIdx)
            inFlightSem.signal()
        }

        lrGroup.wait()
        workerGroup.wait()
    }
}

if #available(macOS 15.4, *), let proc = vtProc as? VTFrameProcessor {
    proc.endSession()
}

vInput.markAsFinished()
ioGroup.wait()

let writeDone = DispatchSemaphore(value: 0)
writer.finishWriting { writeDone.signal() }
writeDone.wait()
if writer.status != .completed {
    fputs("finishWriting failed: \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}

let runS = CFAbsoluteTimeGetCurrent() - tRun0
let totalS = CFAbsoluteTimeGetCurrent() - tTotal0
let effFps = Double(numOutFrames) / runS
print(String(
    format: "WROTE %@ (%d->%d frames %dx%d->%dx%d @ %.1f->%.1ffps + 44.1kHz stereo | ANE=%@ interp=%dx cuts=%d run=%.2fs (%.1f out-fps, load=%.0fms, total=%.2fs))",
    outPath, numInFrames, numOutFrames, lrW, lrH, outW, outH, inFps, outFps,
    useAne ? "SPAN-2x" : "off", interpFactor, sceneCutsDetected, runS, effFps, loadMs, totalS
))

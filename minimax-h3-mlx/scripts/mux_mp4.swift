import Accelerate
import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation

guard CommandLine.arguments.count >= 6 else {
    fputs("Usage: mux_mp4 <video.rgb> <audio.wav> <out.mp4> <width> <height> [fps]\n", stderr)
    exit(1)
}

let rgbPath = CommandLine.arguments[1]
let wavPath = CommandLine.arguments[2]
let outPath = CommandLine.arguments[3]
let width = Int(CommandLine.arguments[4])!
let height = Int(CommandLine.arguments[5])!
let fps: Int32 = CommandLine.arguments.count >= 7 ? Int32(CommandLine.arguments[6])! : 24

let rgbData = try Data(contentsOf: URL(fileURLWithPath: rgbPath), options: .mappedIfSafe)
let frameBytes = width * height * 3
let numFrames = rgbData.count / frameBytes
guard numFrames > 0 else {
    fputs("Empty video.rgb\n", stderr)
    exit(1)
}

let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.removeItem(at: outURL)

// Single-pass hardware AVAssetWriter: H.264 VideoToolbox + AAC Audio (ZERO second-pass re-encode!)
let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
writer.shouldOptimizeForNetworkUse = true

let videoSettings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 14_000_000,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoAllowFrameReorderingKey: false,
    ],
]
let vInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
vInput.expectsMediaDataInRealTime = false

let pbAttrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vInput, sourcePixelBufferAttributes: pbAttrs)
writer.add(vInput)

// Optional audio track from WAV -> AAC 192 kbps in the exact same AVAssetWriter pass
var aReader: AVAssetReader? = nil
var aReaderOut: AVAssetReaderTrackOutput? = nil
var aInput: AVAssetWriterInput? = nil

let wavURL = URL(fileURLWithPath: wavPath)
if FileManager.default.fileExists(atPath: wavPath) {
    let aAsset = AVURLAsset(url: wavURL)
    if let aTrack = aAsset.tracks(withMediaType: .audio).first {
        let reader = try AVAssetReader(asset: aAsset)
        let pcmOutSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        let out = AVAssetReaderTrackOutput(track: aTrack, outputSettings: pcmOutSettings)
        reader.add(out)

        let aacSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVNumberOfChannelsKey: 2,
            AVSampleRateKey: 32_000,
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

let group = DispatchGroup()

// Feed audio track concurrently on a serial queue
if let reader = aReader, let rOut = aReaderOut, let aInp = aInput {
    reader.startReading()
    group.enter()
    let audioQueue = DispatchQueue(label: "ominix.mux.audio")
    let maxDur = CMTime(value: CMTimeValue(numFrames), timescale: fps)
    aInp.requestMediaDataWhenReady(on: audioQueue) {
        while aInp.isReadyForMoreMediaData {
            if let sb = rOut.copyNextSampleBuffer() {
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                if CMTimeCompare(pts, maxDur) >= 0 {
                    aInp.markAsFinished()
                    reader.cancelReading()
                    group.leave()
                    return
                }
                aInp.append(sb)
            } else {
                aInp.markAsFinished()
                group.leave()
                return
            }
        }
    }
}

// Feed video frames using NEON-accelerated vImageConvert_RGB888toBGRA8888
group.enter()
let videoQueue = DispatchQueue(label: "ominix.mux.video")
var frameIdx = 0
vInput.requestMediaDataWhenReady(on: videoQueue) {
    rgbData.withUnsafeBytes { rawBuf in
        let srcBase = rawBuf.bindMemory(to: UInt8.self).baseAddress!
        while vInput.isReadyForMoreMediaData && frameIdx < numFrames {
            var pbOpt: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, adaptor.pixelBufferPool!, &pbOpt)
            let pb = pbOpt!
            CVPixelBufferLockBaseAddress(pb, [])
            let dstBase = CVPixelBufferGetBaseAddress(pb)!
            let dstStride = CVPixelBufferGetBytesPerRow(pb)
            let srcFrame = UnsafeMutableRawPointer(mutating: srcBase.advanced(by: frameIdx * frameBytes))
            var srcV = vImage_Buffer(
                data: srcFrame,
                height: vImagePixelCount(height),
                width: vImagePixelCount(width),
                rowBytes: width * 3
            )
            var dstV = vImage_Buffer(
                data: dstBase,
                height: vImagePixelCount(height),
                width: vImagePixelCount(width),
                rowBytes: dstStride
            )
            vImageConvert_RGB888toBGRA8888(&srcV, nil, 255, &dstV, false, vImage_Flags(kvImageNoFlags))
            CVPixelBufferUnlockBaseAddress(pb, [])
            let pts = CMTime(value: CMTimeValue(frameIdx), timescale: fps)
            adaptor.append(pb, withPresentationTime: pts)
            frameIdx += 1
        }
        if frameIdx >= numFrames {
            vInput.markAsFinished()
            group.leave()
        }
    }
}

group.wait()

let writeDone = DispatchSemaphore(value: 0)
writer.finishWriting { writeDone.signal() }
writeDone.wait()
if writer.status != .completed {
    fputs("finishWriting failed: \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}
print("WROTE \(outPath) (\(numFrames) frames @ \(fps)fps + stereo audio)")

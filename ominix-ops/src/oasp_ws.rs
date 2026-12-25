//! Zero-dependency RFC 6455 WebSocket framing & handshake for native `OASP/1.0-draft` (`/v1/oasp/ws`).

use std::io::{self, Read, Write};

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Standard FIPS 180-4 SHA-1 (used strictly for RFC 6455 `Sec-WebSocket-Accept`).
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, &word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn ws_accept_key(client_key: &str) -> String {
    let mut combined = String::with_capacity(client_key.len() + WS_GUID.len());
    combined.push_str(client_key.trim());
    combined.push_str(WS_GUID);
    base64_encode(&sha1(combined.as_bytes()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsFrame {
    Text(String),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close,
}

/// Read one complete RFC 6455 message (assembling fragmented frames transparently).
pub fn read_ws_message<R: Read>(reader: &mut R) -> io::Result<Option<WsFrame>> {
    let mut assembled = Vec::new();
    let mut active_opcode: Option<u8> = None;

    loop {
        let mut hdr = [0u8; 2];
        match reader.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let fin = (hdr[0] & 0x80) != 0;
        let opcode = hdr[0] & 0x0F;
        let masked = (hdr[1] & 0x80) != 0;
        let len7 = (hdr[1] & 0x7F) as u64;

        let payload_len: usize = if len7 < 126 {
            len7 as usize
        } else if len7 == 126 {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            u16::from_be_bytes(b) as usize
        } else {
            let mut b = [0u8; 8];
            reader.read_exact(&mut b)?;
            u64::from_be_bytes(b) as usize
        };

        let mask_key = if masked {
            let mut m = [0u8; 4];
            reader.read_exact(&mut m)?;
            Some(m)
        } else {
            None
        };

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            reader.read_exact(&mut payload)?;
        }
        if let Some(m) = mask_key {
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= m[i & 3];
            }
        }

        // Control frames (Close=8, Ping=9, Pong=10) can interleave inside fragmented streams
        match opcode {
            0x8 => return Ok(Some(WsFrame::Close)),
            0x9 => return Ok(Some(WsFrame::Ping(payload))),
            0xA => return Ok(Some(WsFrame::Pong(payload))),
            0x1 | 0x2 => {
                active_opcode = Some(opcode);
                assembled.clear();
                assembled.extend_from_slice(&payload);
                if fin {
                    let text = String::from_utf8(assembled)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    return Ok(Some(WsFrame::Text(text)));
                }
            }
            0x0 => {
                if active_opcode.is_some() {
                    assembled.extend_from_slice(&payload);
                    if fin {
                        let text = String::from_utf8(assembled)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                        return Ok(Some(WsFrame::Text(text)));
                    }
                }
            }
            _ => {}
        }
    }
}

/// Write an unmasked server-to-client RFC 6455 frame.
pub fn write_ws_frame<W: Write>(writer: &mut W, opcode: u8, payload: &[u8]) -> io::Result<()> {
    let mut hdr = Vec::with_capacity(10);
    hdr.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len < 126 {
        hdr.push(len as u8);
    } else if len <= 65535 {
        hdr.push(126);
        hdr.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        hdr.push(127);
        hdr.extend_from_slice(&(len as u64).to_be_bytes());
    }
    writer.write_all(&hdr)?;
    if !payload.is_empty() {
        writer.write_all(payload)?;
    }
    writer.flush()
}

pub fn write_ws_text<W: Write>(writer: &mut W, text: &str) -> io::Result<()> {
    write_ws_frame(writer, 0x1, text.as_bytes())
}

pub fn write_ws_pong<W: Write>(writer: &mut W, payload: &[u8]) -> io::Result<()> {
    write_ws_frame(writer, 0xA, payload)
}

pub fn write_ws_close<W: Write>(writer: &mut W) -> io::Result<()> {
    write_ws_frame(writer, 0x8, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rfc6455_accept_vector() {
        // Official RFC 6455 Section 4.2.2 test vector!
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn test_ws_frame_roundtrip_large() {
        let big = "hello-oasp-".repeat(200);
        let mut buf = Vec::new();
        write_ws_text(&mut buf, &big).unwrap();
        let mut cur = io::Cursor::new(buf);
        let got = read_ws_message(&mut cur).unwrap().unwrap();
        assert_eq!(got, WsFrame::Text(big));
    }
}

//! WAV files, if they are as the model needs them: one channel, 16,000 samples a second, as 16-bit whole numbers or 32-bit floats.
//! Anything else is an error that says what it is. Nothing is resampled or mixed down.
#![forbid(unsafe_code)]

use crate::error::Error;

const HOW: &str = "(this makes a file that works: ffmpeg -i in -ar 16000 -ac 1 -c:a pcm_s16le out.wav)";

/// The samples in the bytes of a WAV file, from -1 to 1.
pub fn read(file: &[u8]) -> Result<Vec<f32>, Error> {
    let error = |what: &str| Err(Error::Audio(format!("{what} {HOW}")));
    let size = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let short = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let Some((head, mut rest)) = file.split_at_checked(12).filter(|(h, _)| h.starts_with(b"RIFF") && h.ends_with(b"WAVE")) else {
        return error("not a WAV file");
    };
    // programs that write to a pipe can't go back to fill in the lengths
    let unknown = |n: u32| n >= 0x7fff_f000 || n == 0 && size(&head[4..]) == 0;
    let mut floats = None;
    while let Some((chunk, after)) = rest.split_at_checked(8) {
        let n = size(&chunk[4..]);
        let data = chunk.starts_with(b"data");
        let n = if data && unknown(n) { after.len() } else { n as usize };
        let Some((body, next)) = after.split_at_checked(n) else {
            return Err(Error::Audio(format!(
                "a WAV file that was cut short: a part of it should have {n} bytes, and there are {}",
                after.len()
            )));
        };
        rest = next.get(n % 2..).unwrap_or_default(); // each part is filled up to an even length
        if chunk.starts_with(b"fmt ") {
            if n < 16 {
                return error("a WAV file with a damaged header");
            }
            let (mut kind, channels, rate, bits) = (short(body), short(&body[2..]), size(&body[4..]), short(&body[14..]));
            if kind == 0xfffe && n >= 26 {
                kind = short(&body[24..]);
            }
            floats = match (kind, bits) {
                _ if channels != 1 => return error(&format!("a WAV file with {channels} channels, not one")),
                _ if rate != 16000 => return error(&format!("a WAV file with {rate} samples a second, not 16000")),
                (1, 16) => Some(false),
                (3, 32) => Some(true),
                _ => return error(&format!("a WAV file in a format that isn't known here (number {kind}, {bits} bits)")),
            };
        } else if data {
            return match floats {
                Some(true) => Ok(body.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
                Some(false) => Ok(body.as_chunks().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect()),
                None => error("a WAV file that doesn't say what is in it"),
            };
        }
    }
    error("a WAV file without any sound in it")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(name: &[u8], body: &[u8]) -> Vec<u8> {
        [name, &(body.len() as u32).to_le_bytes(), body, &[0][..body.len() % 2]].concat()
    }
    fn format(kind: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let (a, b) = (kind.to_le_bytes(), channels.to_le_bytes());
        part(b"fmt ", &[&a[..], &b, &rate.to_le_bytes(), &[0; 6], &bits.to_le_bytes()].concat())
    }
    fn wav(parts: &[Vec<u8>]) -> Vec<u8> {
        let parts = parts.concat();
        [b"RIFF", &(parts.len() as u32 + 4).to_le_bytes()[..], b"WAVE", &parts].concat()
    }
    fn why(file: &[u8]) -> String {
        read(file).unwrap_err().to_string()
    }

    #[test]
    fn good_files() {
        let whole: Vec<u8> = [0i16, 16384, -32768].iter().flat_map(|x| x.to_le_bytes()).collect();
        let right = vec![0.0, 0.5, -1.0];
        assert_eq!(read(&wav(&[format(1, 1, 16000, 16), part(b"data", &whole)])).unwrap(), right);
        // other parts in between, one of them of an odd length, and something after the sound
        let file =
            wav(&[part(b"LIST", b"abc"), format(1, 1, 16000, 16), part(b"fact", b"1234"), part(b"data", &whole), part(b"id3 ", b"x")]);
        assert_eq!(read(&file).unwrap(), right);
        let floats: Vec<u8> = right.iter().flat_map(|x: &f32| x.to_le_bytes()).collect();
        assert_eq!(read(&wav(&[format(3, 1, 16000, 32), part(b"data", &floats)])).unwrap(), right);
        // the longer header
        let mut long = format(0xfffe, 1, 16000, 32)[8..].to_vec();
        long.extend([22, 0, 32, 0, 4, 0, 0, 0, 3, 0]);
        long.extend([0; 14]);
        assert_eq!(read(&wav(&[part(b"fmt ", &long), part(b"data", &floats)])).unwrap(), right);
        // from a pipe
        let mut file = wav(&[format(1, 1, 16000, 16), part(b"data", &whole)]);
        file[40..44].fill(0xff);
        assert_eq!(read(&file).unwrap(), right);
        file[40..44].fill(0);
        file[4..8].fill(0);
        assert_eq!(read(&file).unwrap(), right);
        assert!(read(&wav(&[format(1, 1, 16000, 16), part(b"data", b"")])).unwrap().is_empty());
    }

    #[test]
    fn bad_files() {
        let sound = part(b"data", &[0; 64]);
        assert!(why(b"").contains("not a WAV"));
        assert!(why(b"ID3 and so on and so on").contains("not a WAV"));
        assert!(why(&wav(&[format(1, 2, 16000, 16), sound.clone()])).contains("2 channels"));
        assert!(why(&wav(&[format(1, 1, 44100, 16), sound.clone()])).contains("44100"));
        assert!(why(&wav(&[format(1, 1, 16000, 24), sound.clone()])).contains("24 bits"));
        assert!(why(&wav(&[format(7, 1, 16000, 8), sound.clone()])).contains("number 7"));
        assert!(why(&wav(std::slice::from_ref(&sound))).contains("doesn't say"));
        assert!(why(&wav(&[format(1, 1, 16000, 16)])).contains("without any sound"));
        assert!(why(&wav(&[part(b"fmt ", b"12345678"), sound.clone()])).contains("damaged"));
        // every place to cut it, and every byte changed, is an answer or an error
        let file = wav(&[format(1, 1, 16000, 16), sound]);
        for n in 0..file.len() {
            assert!(read(&file[..n]).is_err(), "{n}");
            for x in [0, 1, 0x7f, 0x80, 0xff] {
                let mut f = file.clone();
                f[n] = x;
                let _ = read(&f);
            }
        }
    }
}

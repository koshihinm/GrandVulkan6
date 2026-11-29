//! Root signatures in their serialized form, written and read here: a DXBC
//! container with one `RTS0` part, as `D3D12SerializeRootSignature` makes
//! (versions 1.0, 1.1 and 1.2), so that blobs the title kept from elsewhere
//! and ours read alike. The container's checksum is left zero: nothing that
//! reads these blobs checks it.
//!
//! [`Blob`] is the `ID3DBlob` the serializers hand out, and [`Deserializer`]
//! the `ID3D12RootSignatureDeserializer`, which gives back a 1.0 description.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::object::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, HRESULT, IUNKNOWN, Iid, S_OK, guid};

/// Root parameter types.
const TABLE: u32 = 0;
const CONSTANTS: u32 = 1;
const CBV: u32 = 2;
const UAV: u32 = 4;

/// `D3D12_DESCRIPTOR_RANGE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Range {
    pub kind: u32,
    pub count: u32,
    pub register: u32,
    pub space: u32,
    pub offset: u32,
}

/// `D3D12_DESCRIPTOR_RANGE1`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Range1 {
    kind: u32,
    count: u32,
    register: u32,
    space: u32,
    flags: u32,
    offset: u32,
}

/// `D3D12_ROOT_PARAMETER` and `D3D12_ROOT_PARAMETER1`: the payload is the
/// union (a table: count then ranges; constants: register, space, count; a
/// descriptor: register, space, flags in the second form). The union is
/// 8-aligned (it holds a pointer), so 32 bytes in all.
#[repr(C)]
#[derive(Clone, Copy)]
struct Parameter {
    kind: u32,
    _gap: u32,
    payload: [u32; 4],
    visibility: u32,
    _end: u32,
}

/// `D3D12_STATIC_SAMPLER_DESC` (13 words) and `..._DESC1` (14: the flags).
const SAMPLER_WORDS: [usize; 2] = [13, 14];

/// What a description says, owned.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Signature {
    /// 1 (1.0), 2 (1.1) or 3 (1.2).
    pub version: u32,
    pub parameters: Vec<Param>,
    /// Each sampler's words: 13, or 14 in version 1.2.
    pub samplers: Vec<Vec<u32>>,
    pub flags: u32,
}

/// A root parameter, owned.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Param {
    pub kind: u32,
    pub visibility: u32,
    pub body: Body,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Body {
    /// Ranges, with each one's flags (zero in version 1.0).
    Table(Vec<(Range, u32)>),
    Constants { register: u32, space: u32, values: u32 },
    Descriptor { register: u32, space: u32, flags: u32 },
}

impl Signature {
    /// Reads a description as the title lays it out (PC layout).
    ///
    /// # Safety
    /// `parameters` and `samplers` point to `count` entries each of the
    /// structures of `version`, and tables to their ranges.
    pub(crate) unsafe fn read(
        version: u32,
        parameters: *const c_void,
        parameter_count: u32,
        samplers: *const c_void,
        sampler_count: u32,
        flags: u32,
    ) -> Option<Signature> {
        if !(1..=3).contains(&version)
            || (parameter_count > 0 && parameters.is_null())
            || (sampler_count > 0 && samplers.is_null())
        {
            return None;
        }
        let newer = version >= 2;
        let mut out = Signature { version, flags, ..Signature::default() };
        for i in 0..parameter_count as usize {
            // SAFETY: the caller's.
            let p = unsafe { parameters.cast::<Parameter>().add(i).read_unaligned() };
            let body = match p.kind {
                TABLE => {
                    let count = p.payload[0] as usize;
                    let at = (u64::from(p.payload[2]) | (u64::from(p.payload[3]) << 32)) as usize as *const u8;
                    if count > 0 && at.is_null() {
                        return None;
                    }
                    let ranges = (0..count)
                        .map(|r| {
                            if newer {
                                // SAFETY: the caller's.
                                let r = unsafe { at.cast::<Range1>().add(r).read_unaligned() };
                                let plain = Range { kind: r.kind, count: r.count, register: r.register, space: r.space, offset: r.offset };
                                (plain, r.flags)
                            } else {
                                // SAFETY: the caller's.
                                (unsafe { at.cast::<Range>().add(r).read_unaligned() }, 0)
                            }
                        })
                        .collect();
                    Body::Table(ranges)
                }
                CONSTANTS => Body::Constants { register: p.payload[0], space: p.payload[1], values: p.payload[2] },
                CBV..=UAV => Body::Descriptor {
                    register: p.payload[0],
                    space: p.payload[1],
                    flags: if newer { p.payload[2] } else { 0 },
                },
                _ => return None,
            };
            out.parameters.push(Param { kind: p.kind, visibility: p.visibility, body });
        }
        let words = SAMPLER_WORDS[usize::from(version == 3)];
        for i in 0..sampler_count as usize {
            // SAFETY: the caller's.
            let sampler = unsafe { std::slice::from_raw_parts(samplers.cast::<u32>().add(i * words), words) };
            out.samplers.push(sampler.to_vec());
        }
        Some(out)
    }

    /// The `RTS0` part.
    fn part(&self) -> Vec<u8> {
        let newer = self.version >= 2;
        let mut words: Vec<u32> = Vec::new();
        let header = 6;
        let params_at = header;
        words.extend([self.version, self.parameters.len() as u32, (params_at * 4) as u32, self.samplers.len() as u32, 0, self.flags]);
        words.resize(params_at + 3 * self.parameters.len(), 0);
        for (i, p) in self.parameters.iter().enumerate() {
            let at = words.len();
            words[params_at + 3 * i] = p.kind;
            words[params_at + 3 * i + 1] = p.visibility;
            words[params_at + 3 * i + 2] = (at * 4) as u32;
            match &p.body {
                Body::Table(ranges) => {
                    words.extend([ranges.len() as u32, ((at + 2) * 4) as u32]);
                    for &(r, flags) in ranges {
                        if newer {
                            words.extend([r.kind, r.count, r.register, r.space, flags, r.offset]);
                        } else {
                            words.extend([r.kind, r.count, r.register, r.space, r.offset]);
                        }
                    }
                }
                &Body::Constants { register, space, values } => words.extend([register, space, values]),
                &Body::Descriptor { register, space, flags } => {
                    words.extend([register, space]);
                    if newer {
                        words.push(flags);
                    }
                }
            }
        }
        words[4] = (words.len() * 4) as u32;
        for s in &self.samplers {
            words.extend(s);
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The whole serialized blob: a container with the `RTS0` part.
    pub(crate) fn serialize(&self) -> Vec<u8> {
        let part = self.part();
        let header = 4 + 16 + 4 + 4 + 4 + 4;
        let total = header + 8 + part.len();
        let mut out = Vec::with_capacity(total);
        out.extend(b"DXBC");
        out.extend([0u8; 16]);
        out.extend(1u32.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend((header as u32).to_le_bytes());
        out.extend(b"RTS0");
        out.extend((part.len() as u32).to_le_bytes());
        out.extend(part);
        out
    }

    /// Reads a serialized blob (a container with an `RTS0` part, or the
    /// bare part).
    pub(crate) fn parse(blob: &[u8]) -> Option<Signature> {
        let part = rts0(blob)?;
        let word = |at: usize| -> Option<u32> { Some(u32::from_le_bytes(part.get(at..at + 4)?.try_into().ok()?)) };
        let version = word(0)?;
        if !(1..=3).contains(&version) {
            return None;
        }
        let newer = version >= 2;
        let (count, params_at, sampler_count, samplers_at, flags) =
            (word(4)? as usize, word(8)? as usize, word(12)? as usize, word(16)? as usize, word(20)?);
        let mut out = Signature { version, flags, ..Signature::default() };
        for i in 0..count {
            let at = params_at + 12 * i;
            let (kind, visibility, payload) = (word(at)?, word(at + 4)?, word(at + 8)? as usize);
            let body = match kind {
                TABLE => {
                    let (n, ranges_at) = (word(payload)? as usize, word(payload + 4)? as usize);
                    let size = if newer { 24 } else { 20 };
                    let ranges = (0..n)
                        .map(|r| {
                            let at = ranges_at + size * r;
                            let range = |o: usize| word(at + 4 * o);
                            Some(if newer {
                                (Range { kind: range(0)?, count: range(1)?, register: range(2)?, space: range(3)?, offset: range(5)? }, range(4)?)
                            } else {
                                (Range { kind: range(0)?, count: range(1)?, register: range(2)?, space: range(3)?, offset: range(4)? }, 0)
                            })
                        })
                        .collect::<Option<Vec<_>>>()?;
                    Body::Table(ranges)
                }
                CONSTANTS => Body::Constants { register: word(payload)?, space: word(payload + 4)?, values: word(payload + 8)? },
                CBV..=UAV => Body::Descriptor {
                    register: word(payload)?,
                    space: word(payload + 4)?,
                    flags: if newer { word(payload + 8)? } else { 0 },
                },
                _ => return None,
            };
            out.parameters.push(Param { kind, visibility, body });
        }
        let words = SAMPLER_WORDS[usize::from(version == 3)];
        for i in 0..sampler_count {
            let at = samplers_at + 4 * words * i;
            out.samplers.push((0..words).map(|w| word(at + 4 * w)).collect::<Option<Vec<_>>>()?);
        }
        Some(out)
    }
}

/// The `RTS0` part of a blob.
fn rts0(blob: &[u8]) -> Option<&[u8]> {
    if !blob.starts_with(b"DXBC") {
        return Some(blob);
    }
    let word = |at: usize| -> Option<usize> { Some(u32::from_le_bytes(blob.get(at..at + 4)?.try_into().ok()?) as usize) };
    let parts = word(28)?;
    (0..parts).find_map(|i| {
        let at = word(32 + 4 * i)?;
        (blob.get(at..at + 4)? == b"RTS0").then_some(())?;
        let size = word(at + 4)?;
        blob.get(at + 8..at + 8 + size)
    })
}

/// `ID3DBlob` (`ID3D10Blob`).
const BLOB_IID: Iid = guid(0x8ba5fb08, 0x5195, 0x40e2, [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02]);
/// `ID3D12RootSignatureDeserializer`.
const DESERIALIZER_IID: Iid = guid(0x34ab647b, 0x3cc8, 0x46ac, [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46]);

/// A COM object of ours: its table, its references, then what it holds.
#[repr(C)]
struct Com<T> {
    functions: *const *const (),
    refs: AtomicU32,
    iid: Iid,
    value: T,
}

impl<T> Com<T> {
    fn hand_out(functions: *const *const (), iid: Iid, value: T) -> *mut c_void {
        Box::into_raw(Box::new(Com { functions, refs: AtomicU32::new(1), iid, value })).cast()
    }
}

/// # Safety
/// `this` is a `Com<T>`.
unsafe fn com<'a, T>(this: *mut c_void) -> &'a Com<T> {
    // SAFETY: the caller's.
    unsafe { &*this.cast::<Com<T>>() }
}

extern "system" fn query<T>(this: *mut c_void, iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: one of our objects; the caller passes an id (null is tolerated).
    let (object, iid) = unsafe { (com::<T>(this), iid.as_ref()) };
    let found = iid.is_some_and(|i| *i == IUNKNOWN || *i == object.iid);
    // SAFETY: checked non-null.
    unsafe { out.write(if found { this } else { std::ptr::null_mut() }) };
    if !found {
        return E_NOINTERFACE;
    }
    object.refs.fetch_add(1, Ordering::Relaxed);
    S_OK
}

extern "system" fn add_ref<T>(this: *mut c_void) -> u32 {
    // SAFETY: one of our objects.
    unsafe { com::<T>(this) }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut c_void) -> u32 {
    // SAFETY: one of our objects.
    let left = unsafe { com::<T>(this) }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference: made by `Com::hand_out`.
        drop(unsafe { Box::from_raw(this.cast::<Com<T>>()) });
    }
    left
}

extern "system" fn blob_pointer(this: *mut c_void) -> *const u8 {
    // SAFETY: one of our blobs.
    unsafe { com::<Vec<u8>>(this) }.value.as_ptr()
}

extern "system" fn blob_size(this: *mut c_void) -> usize {
    // SAFETY: one of our blobs.
    unsafe { com::<Vec<u8>>(this) }.value.len()
}

#[repr(transparent)]
struct Functions<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Functions<N> {}

static BLOB: Functions<5> = Functions([
    query::<Vec<u8>> as *const (),
    add_ref::<Vec<u8>> as *const (),
    release::<Vec<u8>> as *const (),
    blob_pointer as *const (),
    blob_size as *const (),
]);

/// A new blob holding `bytes`, with one reference.
pub(crate) fn blob(bytes: Vec<u8>) -> *mut c_void {
    Com::hand_out(BLOB.0.as_ptr(), BLOB_IID, bytes)
}

/// What a deserializer hands out: the 1.0 description and what it points to.
struct Described {
    desc: super::Desc,
    _parameters: Vec<Parameter>,
    _ranges: Vec<Vec<Range>>,
    _samplers: Vec<u32>,
}

// SAFETY: the description points into the vectors beside it, which nothing changes.
unsafe impl Send for Described {}
// SAFETY: as above.
unsafe impl Sync for Described {}

extern "system" fn described(this: *mut c_void) -> *const super::Desc {
    // SAFETY: one of our deserializers.
    &raw const unsafe { com::<Described>(this) }.value.desc
}

static DESERIALIZER: Functions<4> = Functions([
    query::<Described> as *const (),
    add_ref::<Described> as *const (),
    release::<Described> as *const (),
    described as *const (),
]);

/// A deserializer of `blob` asked for as `iid`, written to `out`.
pub(crate) fn deserializer(blob: &[u8], iid: &Iid, out: *mut *mut c_void) -> HRESULT {
    if *iid != DESERIALIZER_IID && *iid != IUNKNOWN {
        // SAFETY: the caller checked `out`.
        unsafe { out.write(std::ptr::null_mut()) };
        return E_NOINTERFACE;
    }
    let Some(signature) = Signature::parse(blob) else {
        return E_INVALIDARG;
    };
    let ranges: Vec<Vec<Range>> = signature
        .parameters
        .iter()
        .map(|p| match &p.body {
            Body::Table(r) => r.iter().map(|&(r, _)| r).collect(),
            _ => Vec::new(),
        })
        .collect();
    let parameters: Vec<Parameter> = signature
        .parameters
        .iter()
        .zip(&ranges)
        .map(|(p, ranges)| {
            let payload = match p.body {
                Body::Table(_) => {
                    let at = ranges.as_ptr() as u64;
                    [ranges.len() as u32, 0, at as u32, (at >> 32) as u32]
                }
                Body::Constants { register, space, values } => [register, space, values, 0],
                Body::Descriptor { register, space, .. } => [register, space, 0, 0],
            };
            Parameter { kind: p.kind, _gap: 0, payload, visibility: p.visibility, _end: 0 }
        })
        .collect();
    // The 1.0 description's samplers are 13 words each.
    let samplers: Vec<u32> = signature.samplers.iter().flat_map(|s| s[..13].iter().copied()).collect();
    let desc = super::Desc {
        parameter_count: parameters.len() as u32,
        parameters: parameters.as_ptr().cast(),
        sampler_count: signature.samplers.len() as u32,
        samplers: samplers.as_ptr().cast(),
        flags: signature.flags,
    };
    let made = Described { desc, _parameters: parameters, _ranges: ranges, _samplers: samplers };
    // SAFETY: the caller checked `out`.
    unsafe { out.write(Com::hand_out(DESERIALIZER.0.as_ptr(), DESERIALIZER_IID, made)) };
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(version: u32) -> Signature {
        let words = SAMPLER_WORDS[usize::from(version == 3)];
        Signature {
            version,
            parameters: vec![
                Param {
                    kind: TABLE,
                    visibility: 0,
                    body: Body::Table(vec![
                        (Range { kind: 0, count: 4, register: 1, space: 0, offset: 0 }, if version >= 2 { 8 } else { 0 }),
                        (Range { kind: 2, count: u32::MAX, register: 0, space: 3, offset: 4 }, 0),
                    ]),
                },
                Param { kind: CONSTANTS, visibility: 5, body: Body::Constants { register: 2, space: 1, values: 16 } },
                Param { kind: CBV, visibility: 1, body: Body::Descriptor { register: 0, space: 0, flags: 0 } },
            ],
            samplers: vec![(0..words as u32).collect()],
            flags: 0x41,
        }
    }

    #[test]
    fn every_version_reads_back_as_written() {
        for version in 1..=3 {
            let s = sample(version);
            assert_eq!(Signature::parse(&s.serialize()).as_ref(), Some(&s), "version {version}");
            assert_eq!(Signature::parse(&s.part()).as_ref(), Some(&s), "bare part, version {version}");
        }
    }

    #[test]
    fn the_title_s_description_is_read_in_its_layout() {
        let ranges = [Range { kind: 1, count: 2, register: 3, space: 4, offset: 5 }];
        let at = ranges.as_ptr() as u64;
        let parameters = [
            Parameter { kind: TABLE, _gap: 0, payload: [1, 0, at as u32, (at >> 32) as u32], visibility: 0, _end: 0 },
            Parameter { kind: CONSTANTS, _gap: 0, payload: [7, 0, 2, 0], visibility: 1, _end: 0 },
        ];
        assert_eq!(std::mem::size_of::<Parameter>(), 32);
        assert_eq!(std::mem::offset_of!(Parameter, payload), 8);
        assert_eq!(std::mem::offset_of!(Parameter, visibility), 24);
        let samplers = [0u32; 13];
        // SAFETY: the arrays above, in the 1.0 layout.
        let s = unsafe { Signature::read(1, parameters.as_ptr().cast(), 2, samplers.as_ptr().cast(), 1, 3) }.unwrap();
        assert_eq!(s.parameters[0].body, Body::Table(vec![(ranges[0], 0)]));
        assert_eq!(s.parameters[1].body, Body::Constants { register: 7, space: 0, values: 2 });
        assert_eq!(s.samplers, vec![vec![0; 13]]);
        // SAFETY: null with no entries.
        assert!(unsafe { Signature::read(9, std::ptr::null(), 0, std::ptr::null(), 0, 0) }.is_none());
    }

    #[test]
    fn blobs_and_deserializers_count_their_references() {
        let b = blob(vec![1, 2, 3]);
        assert_eq!(blob_size(b), 3);
        // SAFETY: the blob's three bytes.
        assert_eq!(unsafe { *blob_pointer(b).add(2) }, 3);
        assert_eq!(add_ref::<Vec<u8>>(b), 2);
        assert_eq!(release::<Vec<u8>>(b), 1);
        assert_eq!(release::<Vec<u8>>(b), 0);

        let bytes = sample(2).serialize();
        let mut out = std::ptr::null_mut();
        assert_eq!(deserializer(&bytes, &DESERIALIZER_IID, &mut out), S_OK);
        // SAFETY: the description just made.
        let desc = unsafe { &*described(out) };
        assert_eq!((desc.parameter_count, desc.sampler_count, desc.flags), (3, 1, 0x41));
        // SAFETY: three 1.0 parameters.
        let first = unsafe { desc.parameters.cast::<Parameter>().read() };
        assert_eq!((first.kind, first.payload[0]), (TABLE, 2));
        assert_eq!(release::<Described>(out), 0);
        assert_eq!(deserializer(&bytes, &BLOB_IID, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(deserializer(b"DXBCnope", &DESERIALIZER_IID, &mut out), E_INVALIDARG);
    }
}

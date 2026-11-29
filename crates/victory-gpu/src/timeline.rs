//! Spans of ours ([`span`]): named stretches of the title's calls. The
//! timeline that recorded them (a Chrome trace of a few frames) went with the
//! Direct3D 12 back end; the spans stay where they are, costing nothing, for
//! a Vulkan-side timeline to record again.

/// A span of ours: from where it is made until it is dropped.
pub struct Span;

impl Span {
    /// The span ends here and another begins.
    #[inline(always)]
    pub fn next(&mut self, _name: &'static str) {}

    /// The span ends here.
    #[inline(always)]
    pub fn end(self) {}
}

/// A span named `name`.
#[inline(always)]
pub fn span(_name: &'static str) -> Span {
    Span
}

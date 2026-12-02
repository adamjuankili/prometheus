//! Command signatures: the record layout of indirect execution. Kept for
//! translating it later.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{
    self, COMMAND_SIGNATURE, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const SIGNATURE_IIDS: [Iid; 4] = [
    guid(
        0xc36a797c,
        0xec80,
        0x4f0a,
        [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Desc {
    stride: u32,
    count: u32,
    /// Each a type and up to three 32-bit fields.
    arguments: *const [u32; 4],
    nodes: u32,
}

#[repr(C)]
struct Signature {
    object: Object,
    stride: u32,
    arguments: Vec<[u32; 4]>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    _root: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.arguments.is_null() && desc.count > 0 {
        return E_INVALIDARG;
    }
    let arguments = if desc.count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` argument descriptions.
        unsafe { std::slice::from_raw_parts(desc.arguments, desc.count as usize) }.to_vec()
    };
    tracing::debug!(stride = desc.stride, ?arguments, "command signature");
    let signature = Box::new(Signature {
        object: Object::new(&FUNCTIONS),
        stride: desc.stride,
        arguments,
    });
    object::hand_out(COMMAND_SIGNATURE, signature, iid, &SIGNATURE_IIDS, out)
}

/// A signature's record stride and arguments (type, then up to three
/// fields each).
pub(crate) fn layout<'a>(this: This) -> Option<(u32, &'a [[u32; 4]])> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our signatures.
    let s = unsafe { &*this.cast::<Signature>() };
    Some((s.stride, &s.arguments))
}

/// How the host runs an execution of a signature ([`plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// One argument run as `kind` (PC numbering: 0 draw, 1 indexed draw, 2
    /// dispatch, 10 mesh dispatch) `offset` bytes into each record; with
    /// `flush`, an unordered-access barrier on everything first.
    Run { kind: u32, offset: u32, flush: bool },
    /// Not run, and why.
    No(&'static str),
}

/// Argument kinds: PC's (public D3D12 numbering) and the console's own, as
/// the title's signatures and our notes name them.
pub(crate) mod kind {
    pub(crate) const DRAW: u32 = 0;
    pub(crate) const DRAW_INDEXED: u32 = 1;
    pub(crate) const DISPATCH: u32 = 2;
    pub(crate) const DISPATCH_MESH: u32 = 10;
    pub(crate) const PADDING: u32 = 100;
    pub(crate) const DISPATCH_X: u32 = 104;
    /// The console's single-pass dispatch: three group counts (stride 12 in
    /// the title's signatures), its flags in the signature.
    pub(crate) const DISPATCH_SINGLE: u32 = 105;
    pub(crate) const BATCH_BREAK: u32 = 106;
    pub(crate) const DISPATCH_MESH_X: u32 = 107;
    pub(crate) const FLUSH: u32 = 108;
}

/// `VICTORY_INDIRECT_CONSOLE=1` (EXP-0042): signatures with the console's
/// own argument kinds run where their layout is known ([`plan`]); off, only
/// one-argument signatures run, as before.
pub(crate) fn console_kinds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CONSOLE").is_some_and(|v| v == "1"))
}

/// The host kind and record bytes of a draw or dispatch argument `kind`.
/// PC's from the public layouts; 105 as the title's signatures have it
/// (three group counts). With `console`, also 104 (a dispatch with flags in
/// the signature: run as a plain dispatch, the flags ignored as 105's are)
/// and 107 (the one-dimensional mesh dispatch: three counts read, the
/// clamp keeping y and z at most 1).
fn runnable(kind: u32, console: bool) -> Option<(u32, u32)> {
    use self::kind::*;
    match kind {
        DRAW => Some((DRAW, 16)),
        DRAW_INDEXED => Some((DRAW_INDEXED, 20)),
        DISPATCH | DISPATCH_SINGLE => Some((DISPATCH, 12)),
        DISPATCH_MESH => Some((DISPATCH_MESH, 12)),
        DISPATCH_X if console => Some((DISPATCH, 12)),
        DISPATCH_MESH_X if console => Some((DISPATCH_MESH, 12)),
        _ => None,
    }
}

/// How an execution of a signature of `stride`-byte records with
/// `arguments` runs on the host.
///
/// Without `console`: a signature of one argument runs as it is (105 as a
/// dispatch); a kind the host has no draw or dispatch for is refused later,
/// where the pipeline is looked at. Anything else is not run.
///
/// With `console` (`VICTORY_INDIRECT_CONSOLE=1`), a signature of one draw or
/// dispatch ([`runnable`]) and any of the console's batch breaks (106),
/// flushes (108: a barrier first) and paddings (100) runs, when where the
/// draw or dispatch lies in the record follows from the signature:
/// - arguments after it change nothing of its place: it is at 0;
/// - breaks and flushes before it take no bytes when the record is no
///   larger than it (stride = its bytes);
/// - one padding before it, and no other argument, takes the record's other
///   bytes: it is at `stride - bytes`. shortcut: assumed, as a record with
///   bytes past its last argument would put it elsewhere.
///
/// Kinds that change state per record (101 topology, 102 descriptor table,
/// 103 pipeline, 109 launch parameters, PC's root arguments and views,
/// dispatch rays) are not run: they need the records split on the CPU or
/// expanded on the card.
pub(crate) fn plan(stride: u32, arguments: &[[u32; 4]], console: bool) -> Plan {
    use self::kind::*;
    if !console {
        return match arguments {
            [[k, ..]] => Plan::Run { kind: if *k == DISPATCH_SINGLE { DISPATCH } else { *k }, offset: 0, flush: false },
            [] => Plan::No("no arguments"),
            _ => Plan::No("more than one argument (VICTORY_INDIRECT_CONSOLE=1 runs some)"),
        };
    }
    let quiet = |k: u32| matches!(k, PADDING | BATCH_BREAK | FLUSH);
    let mut found = None;
    for (i, a) in arguments.iter().enumerate() {
        if let Some(run) = runnable(a[0], true) {
            if found.is_some() {
                return Plan::No("more than one draw or dispatch");
            }
            found = Some((i, run));
        } else if !quiet(a[0]) {
            return Plan::No("an argument that changes state per record");
        }
    }
    let Some((at, (kind, bytes))) = found else {
        return Plan::No("no draw or dispatch");
    };
    let (before, after) = (&arguments[..at], &arguments[at + 1..]);
    let flush = arguments.iter().any(|a| a[0] == FLUSH);
    let offset = if before.is_empty() || (stride == bytes && before.iter().all(|a| a[0] != PADDING)) {
        0
    } else if let [[PADDING, ..]] = before
        && after.is_empty()
    {
        match stride.checked_sub(bytes) {
            Some(pad) if pad > 0 && pad % 4 == 0 => pad,
            _ => return Plan::No("padding before the argument of no size the record gives"),
        }
    } else {
        return Plan::No("arguments before the draw or dispatch of unknown bytes");
    };
    if u64::from(offset) + u64::from(bytes) > u64::from(stride) {
        return Plan::No("records shorter than the argument");
    }
    Plan::Run { kind, offset, flush }
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &SIGNATURE_IIDS).then_some(this);
    object::answer(COMMAND_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Signature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<COMMAND_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK, slot};

    #[test]
    fn null_or_argument_free_descriptions_are_rejected() {
        let null = std::ptr::null();
        let mut signature = null;
        // No description at all.
        assert_eq!(
            create(
                null,
                std::ptr::null(),
                null,
                &SIGNATURE_IIDS[0],
                &mut signature
            ),
            E_INVALIDARG
        );
        assert!(signature.is_null());
        // A count of arguments with nothing behind the pointer.
        let argumentless = Desc {
            stride: 16,
            count: 3,
            arguments: std::ptr::null(),
            nodes: 0,
        };
        assert_eq!(
            create(
                null,
                &argumentless,
                null,
                &SIGNATURE_IIDS[0],
                &mut signature
            ),
            E_INVALIDARG
        );
        assert!(signature.is_null());
    }

    #[test]
    fn signatures_without_arguments_stay_empty() {
        let null = std::ptr::null();
        // Zero arguments and no pointer is a valid, if useless, signature.
        let empty = Desc {
            stride: 16,
            count: 0,
            arguments: std::ptr::null(),
            nodes: 0,
        };
        let mut signature = null;
        assert_eq!(
            create(null, &empty, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        let (stride, arguments) = layout(signature).expect("one of our signatures");
        assert_eq!(stride, 16);
        assert!(arguments.is_empty());
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
        // The argument pointer is not read when the count is zero.
        let none: [[u32; 4]; 0] = [];
        let unread = Desc {
            stride: 16,
            count: 0,
            arguments: none.as_ptr(),
            nodes: 0,
        };
        let mut signature = null;
        assert_eq!(
            create(null, &unread, null, &SIGNATURE_IIDS[1], &mut signature),
            S_OK
        );
        let (_, arguments) = layout(signature).expect("one of our signatures");
        assert!(arguments.is_empty());
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
    }

    #[test]
    fn arguments_are_copied_out_of_title_memory() {
        // A title reuses the memory its description lived in, while
        // ExecuteIndirect reads the layout long after creation.
        assert!(
            layout(std::ptr::null()).is_none(),
            "no signature, no layout"
        );
        let draw = [0u32, 3, 1, 0]; // three vertices, one instance
        let dispatch = [2u32, 4, 1, 1]; // dispatch 4x1x1 groups
        let expected = [draw, dispatch];
        let mut title_memory = expected;
        let desc = Desc {
            stride: 20,
            count: 2,
            arguments: title_memory.as_ptr(),
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut signature = null;
        assert_eq!(
            create(null, &desc, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        title_memory.fill([9, 9, 9, 9]);
        let (stride, arguments) = layout(signature).expect("one of our signatures");
        assert_eq!(stride, 20);
        assert_eq!(arguments, &expected[..]);
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
    }

    #[test]
    fn signatures_answer_their_interfaces_and_count_references() {
        let arguments = [[2u32, 4, 1, 1]]; // dispatch 4x1x1 groups
        let desc = Desc {
            stride: 12,
            count: 1,
            arguments: arguments.as_ptr(),
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut signature = null;
        assert_eq!(
            create(null, &desc, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        assert!(!signature.is_null());
        let query =
            slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(signature, 0x0);
        // Every interface the signature answers to hands out the same object.
        for iid in &SIGNATURE_IIDS {
            let mut out = null;
            assert_eq!(query(signature, iid, &mut out), S_OK);
            assert_eq!(out as usize, signature as usize);
        }
        // An unknown interface writes null behind and reports it missing.
        let unknown = [0u8; 16];
        let mut out = signature;
        assert_eq!(query(signature, &unknown, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // A null interface id is tolerated rather than matched.
        let mut out = signature;
        assert_eq!(query(signature, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // No room for the answer is a pointer error.
        assert_eq!(query(signature, &unknown, std::ptr::null_mut()), E_POINTER);
        // References: one from creation, four from the queries, one added;
        // each release hands back what is left, the last frees the signature.
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x8)(signature),
            6
        );
        let release = slot::<extern "system" fn(This) -> u32>(signature, 0x10);
        for left in [5, 4, 3, 2, 1, 0] {
            assert_eq!(release(signature), left);
        }
    }

    /// An argument description of `kind` (fields unused by the plan).
    fn arg(kind: u32) -> [u32; 4] {
        [kind, 0, 0, 0]
    }

    #[test]
    fn without_console_kinds_one_argument_runs_as_before() {
        // The title's five signatures (logs of 2026-11-26): 105 is a dispatch.
        for (stride, k, want) in [(16, 0, 0), (20, 1, 1), (12, 2, 2), (12, 10, 10), (12, 105, 2)] {
            assert_eq!(plan(stride, &[[k, 0, 60000, 0]], false), Plan::Run { kind: want, offset: 0, flush: false });
        }
        // A console kind alone passes through as before (refused where the
        // pipeline is looked at).
        assert_eq!(plan(12, &[arg(104)], false), Plan::Run { kind: 104, offset: 0, flush: false });
        assert!(matches!(plan(16, &[arg(106), arg(0)], false), Plan::No(_)));
        assert!(matches!(plan(16, &[], false), Plan::No(_)));
    }

    #[test]
    fn console_kinds_run_where_the_layout_follows_from_the_signature() {
        use super::kind::*;
        let run = |kind, offset, flush| Plan::Run { kind, offset, flush };
        // The standard ones as without the switch.
        assert_eq!(plan(12, &[arg(DISPATCH_SINGLE)], true), run(DISPATCH, 0, false));
        assert_eq!(plan(20, &[arg(DRAW_INDEXED)], true), run(DRAW_INDEXED, 0, false));
        // Dispatch with flags and the one-dimensional mesh dispatch.
        assert_eq!(plan(12, &[arg(DISPATCH_X)], true), run(DISPATCH, 0, false));
        assert_eq!(plan(16, &[arg(DISPATCH_MESH_X)], true), run(DISPATCH_MESH, 0, false));
        // ... whose records must hold three counts.
        assert!(matches!(plan(4, &[arg(DISPATCH_MESH_X)], true), Plan::No(_)));
        // Breaks and flushes after the argument: at 0, whatever the stride.
        assert_eq!(plan(32, &[arg(DRAW), arg(BATCH_BREAK)], true), run(DRAW, 0, false));
        assert_eq!(plan(16, &[arg(DRAW), arg(FLUSH)], true), run(DRAW, 0, true));
        // Before it: only when the record holds nothing else.
        assert_eq!(plan(12, &[arg(FLUSH), arg(BATCH_BREAK), arg(DISPATCH)], true), run(DISPATCH, 0, true));
        assert!(matches!(plan(16, &[arg(BATCH_BREAK), arg(DISPATCH)], true), Plan::No(_)));
        // One padding before it takes the rest of the record.
        assert_eq!(plan(32, &[arg(PADDING), arg(DRAW)], true), run(DRAW, 16, false));
        // ... and nothing after it, which might take some of them.
        for after in [PADDING, FLUSH, BATCH_BREAK] {
            assert!(matches!(plan(24, &[arg(PADDING), arg(DISPATCH), arg(after)], true), Plan::No(_)), "{after}");
        }
        assert!(matches!(plan(16, &[arg(PADDING), arg(DRAW)], true), Plan::No(_)), "no bytes left for the padding");
        assert!(matches!(plan(18, &[arg(PADDING), arg(DRAW)], true), Plan::No(_)), "padding of no whole words");
        assert!(matches!(plan(40, &[arg(PADDING), arg(BATCH_BREAK), arg(DRAW)], true), Plan::No(_)));
        // Padding after it.
        assert_eq!(plan(24, &[arg(DRAW), arg(PADDING)], true), run(DRAW, 0, false));
        // Records shorter than the argument.
        assert!(matches!(plan(12, &[arg(DRAW)], true), Plan::No(_)));
        // State per record, two draws, nothing to run.
        for state in [101, 102, 103, 109, 5, 6, 3] {
            assert!(matches!(plan(32, &[arg(state), arg(DRAW)], true), Plan::No(_)), "{state}");
        }
        assert!(matches!(plan(32, &[arg(DRAW), arg(DRAW)], true), Plan::No(_)));
        assert!(matches!(plan(8, &[arg(BATCH_BREAK), arg(FLUSH)], true), Plan::No(_)));
        assert!(matches!(plan(8, &[], true), Plan::No(_)));
    }

    #[test]
    fn creation_without_an_out_pointer_only_probes() {
        let arguments = [[2u32, 4, 1, 1]]; // dispatch 4x1x1 groups
        let desc = Desc {
            stride: 12,
            count: 1,
            arguments: arguments.as_ptr(),
            nodes: 0,
        };
        // A known interface with no out pointer asks whether creation would
        // succeed; the signature is dropped instead of handed out.
        assert_eq!(
            create(
                std::ptr::null(),
                &desc,
                std::ptr::null(),
                &SIGNATURE_IIDS[0],
                std::ptr::null_mut()
            ),
            S_FALSE
        );
        // A null interface id is tolerated: no interface, no signature.
        let mut signature = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                &desc,
                std::ptr::null(),
                std::ptr::null(),
                &mut signature
            ),
            E_NOINTERFACE
        );
        assert!(signature.is_null());
    }
}

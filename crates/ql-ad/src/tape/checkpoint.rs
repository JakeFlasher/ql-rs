#[cfg(test)]
use super::arena_core::DIRECTORY_LOCKS;
use super::arena_core::{OPTIONAL_STATE_PUBLISHED, OpKey, OpRecord, prefix_last_key};
use crate::scalar::WideVal;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

const ADDR_TABLE_CAP: usize = 16384;

// An explicit zero tag keeps empty tape tables in zero-fill storage.
// A Vec or a rational coefficient can have a nonzero empty representation.
#[derive(Copy, Clone)]
#[repr(u8)]
enum Storage<T> {
    Empty,
    Present(T),
}

impl<T> Storage<T> {
    #[inline]
    fn get(&self) -> &T {
        let Self::Present(value) = self else {
            unreachable!("unallocated tape storage")
        };
        value
    }

    #[inline]
    fn get_mut(&mut self) -> &mut T {
        let Self::Present(value) = self else {
            unreachable!("unallocated tape storage")
        };
        value
    }
}

#[derive(Copy, Clone)]
struct SlabEntry<T> {
    value: T,
    next: u32,
}

pub(super) struct TwoTierSlab<T: Copy, const N: usize> {
    // One-based links reserve zero for the end of a chain.
    inline: [Storage<SlabEntry<T>>; N],
    free_inline: u32,
    pub(super) used_inline: usize,
    overflow: Storage<Vec<SlabEntry<T>>>,
    pub(super) free_overflow: u32,
    pub(super) used_overflow: usize,
}

impl<T: Copy, const N: usize> TwoTierSlab<T, N> {
    pub(super) const fn new() -> Self {
        Self {
            inline: [Storage::Empty; N],
            free_inline: 0,
            used_inline: 0,
            overflow: Storage::Empty,
            free_overflow: 0,
            used_overflow: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn overflow_capacity(&self) -> usize {
        match &self.overflow {
            Storage::Empty => 0,
            Storage::Present(v) => v.capacity(),
        }
    }

    #[inline(always)]
    fn entry(&self, id: u32) -> &SlabEntry<T> {
        if id as usize <= N {
            self.inline[id as usize - 1].get()
        } else {
            &self.overflow.get()[id as usize - N - 1]
        }
    }

    #[inline(always)]
    fn entry_mut(&mut self, id: u32) -> &mut SlabEntry<T> {
        if id as usize <= N {
            self.inline[id as usize - 1].get_mut()
        } else {
            &mut self.overflow.get_mut()[id as usize - N - 1]
        }
    }

    #[inline(always)]
    pub(super) fn get(&self, id: u32) -> &T {
        &self.entry(id).value
    }

    #[inline(always)]
    pub(super) fn get_mut(&mut self, id: u32) -> &mut T {
        &mut self.entry_mut(id).value
    }

    #[inline(always)]
    pub(super) fn next(&self, id: u32) -> u32 {
        self.entry(id).next
    }

    pub(super) fn link(&mut self, id: u32, next: u32) {
        self.entry_mut(id).next = next;
    }

    pub(super) fn allocate(&mut self, value: T) -> u32 {
        let entry = SlabEntry { value, next: 0 };
        if self.used_inline < N {
            let id = if self.free_inline != 0 {
                let id = self.free_inline;
                self.free_inline = self.next(id);
                id
            } else {
                // With no holes, live entries fill the entire prefix.
                self.used_inline as u32 + 1
            };
            self.inline[id as usize - 1] = Storage::Present(entry);
            self.used_inline += 1;
            return id;
        }
        let id = if self.free_overflow != 0 {
            let id = self.free_overflow;
            self.free_overflow = self.next(id);
            *self.entry_mut(id) = entry;
            id
        } else {
            if matches!(self.overflow, Storage::Empty) {
                self.overflow = Storage::Present(Vec::new());
            }
            let entries = self.overflow.get_mut();
            let id = u32::try_from(N + entries.len() + 1).expect("Tape slab index overflow");
            entries.push(entry);
            id
        };
        self.used_overflow += 1;
        id
    }

    pub(super) fn free(&mut self, id: u32) {
        if id as usize <= N {
            self.link(id, self.free_inline);
            self.free_inline = id;
            self.used_inline -= 1;
        } else {
            self.used_overflow -= 1;
            if self.used_overflow == 0 {
                self.overflow = Storage::Empty;
                self.free_overflow = 0;
            } else {
                self.link(id, self.free_overflow);
                self.free_overflow = id;
            }
        }
    }

    pub(super) fn free_chain(&mut self, mut head: u32) {
        while head != 0 {
            let next = self.next(head);
            self.free(head);
            head = next;
        }
    }

    pub(super) fn chain(&self, head: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::successors((head != 0).then_some(head), |&id| {
            let next = self.next(id);
            (next != 0).then_some(next)
        })
    }

    pub(super) fn copy_chain(&mut self, mut source: u32) -> (u32, u32) {
        let mut head = 0;
        let mut tail = 0;
        while source != 0 {
            let copy = self.allocate(*self.get(source));
            if tail == 0 {
                head = copy;
            } else {
                self.link(tail, copy);
            }
            tail = copy;
            source = self.next(source);
        }
        (head, tail)
    }
}

pub(super) trait IndexedSlot: Copy {
    fn tape_id(&self) -> u32;
    fn address(&self) -> usize;
    fn address_mut(&mut self) -> &mut usize;
    fn detach_gen(&self) -> u64;
    fn detach_gen_mut(&mut self) -> &mut u64;
    fn addr_next(&self) -> u32;
    fn addr_next_mut(&mut self) -> &mut u32;
    fn id_next(&self) -> u32;
    fn id_next_mut(&mut self) -> &mut u32;
}

macro_rules! impl_indexed_slot {
    ($slot:ty) => {
        impl $crate::tape::checkpoint::IndexedSlot for $slot {
            fn tape_id(&self) -> u32 {
                self.tape_id
            }
            fn address(&self) -> usize {
                self.address
            }
            fn address_mut(&mut self) -> &mut usize {
                &mut self.address
            }
            fn detach_gen(&self) -> u64 {
                self.detach_gen
            }
            fn detach_gen_mut(&mut self) -> &mut u64 {
                &mut self.detach_gen
            }
            fn addr_next(&self) -> u32 {
                self.addr_next
            }
            fn addr_next_mut(&mut self) -> &mut u32 {
                &mut self.addr_next
            }
            fn id_next(&self) -> u32 {
                self.id_next
            }
            fn id_next_mut(&mut self) -> &mut u32 {
                &mut self.id_next
            }
        }
    };
}
pub(super) use impl_indexed_slot;

pub(super) struct QuarantineRing<const QCAP: usize> {
    // Addresses identify allocations. The directory never dereferences them.
    addr_table: [u32; ADDR_TABLE_CAP],
    id_table: [u32; ADDR_TABLE_CAP],
    quarantine: [(u32, u32, u64, usize); QCAP],
    next_gen: u64,
    quarantine_pos: usize,
}

impl<const QCAP: usize> QuarantineRing<QCAP> {
    pub(super) const NEW: Self = Self {
        addr_table: [0; ADDR_TABLE_CAP],
        id_table: [0; ADDR_TABLE_CAP],
        quarantine: [(0, 0, 0, 0); QCAP],
        next_gen: 0,
        quarantine_pos: 0,
    };

    fn address_hash(address: usize) -> usize {
        ((address >> 3).wrapping_mul(0x9e37_79b9) ^ (address >> 19)) & (ADDR_TABLE_CAP - 1)
    }

    fn id_bucket(tape_id: u32) -> usize {
        tape_id as usize & (ADDR_TABLE_CAP - 1)
    }

    pub(super) fn find<S: IndexedSlot, const N: usize>(
        &self,
        slots: &TwoTierSlab<S, N>,
        address: usize,
    ) -> Option<u32> {
        let mut id = self.addr_table[Self::address_hash(address)];
        while id != 0 {
            let slot = slots.get(id);
            if slot.address() == address {
                return Some(id);
            }
            id = slot.addr_next();
        }
        None
    }

    // A public Vec move can free an address before the active tape next
    // synchronizes. A foreign tape may already own the address by then.
    pub(super) fn previous_owner<S: IndexedSlot, const N: usize>(
        &self,
        slots: &TwoTierSlab<S, N>,
        tape_id: u32,
        address: usize,
    ) -> Option<u32> {
        self.find(slots, address)
            .filter(|&id| slots.get(id).tape_id() == tape_id)
            .or_else(|| {
                self.id_chain(slots, tape_id).find(|&id| {
                    let generation = slots.get(id).detach_gen();
                    generation != 0
                        && self
                            .quarantine
                            .contains(&(id, tape_id, generation, address))
                })
            })
    }

    pub(super) fn id_chain<'a, S: IndexedSlot, const N: usize>(
        &self,
        slots: &'a TwoTierSlab<S, N>,
        tape_id: u32,
    ) -> impl Iterator<Item = u32> + 'a {
        let head = self.id_table[Self::id_bucket(tape_id)];
        std::iter::successors((head != 0).then_some(head), move |&id| {
            let next = slots.get(id).id_next();
            (next != 0).then_some(next)
        })
        .filter(move |&id| slots.get(id).tape_id() == tape_id)
    }

    pub(super) fn insert_id<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::id_bucket(slots.get(id).tape_id());
        *slots.get_mut(id).id_next_mut() = self.id_table[bucket];
        self.id_table[bucket] = id;
    }

    pub(super) fn insert_address<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::address_hash(slots.get(id).address());
        *slots.get_mut(id).addr_next_mut() = self.addr_table[bucket];
        self.addr_table[bucket] = id;
    }

    fn unlink<S: IndexedSlot, const N: usize>(
        head: &mut u32,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
        next_of: impl Fn(&S) -> u32,
        next_mut: impl Fn(&mut S) -> &mut u32,
    ) {
        let mut current = *head;
        let mut previous = 0;
        while current != 0 {
            let next = next_of(slots.get(current));
            if current == id {
                if previous == 0 {
                    *head = next;
                } else {
                    *next_mut(slots.get_mut(previous)) = next;
                }
                return;
            }
            previous = current;
            current = next;
        }
    }

    pub(super) fn remove_id<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::id_bucket(slots.get(id).tape_id());
        Self::unlink(
            &mut self.id_table[bucket],
            slots,
            id,
            S::id_next,
            S::id_next_mut,
        );
    }

    pub(super) fn remove_address<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::address_hash(slots.get(id).address());
        Self::unlink(
            &mut self.addr_table[bucket],
            slots,
            id,
            S::addr_next,
            S::addr_next_mut,
        );
    }

    pub(super) fn detach_foreign<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) -> Option<u32> {
        self.next_gen = self.next_gen.wrapping_add(1);
        if self.next_gen == 0 {
            self.next_gen = 1;
        }
        let generation = self.next_gen;
        let address = slots.get(id).address();
        if address != 0 {
            self.remove_address(slots, id);
        }
        let tape_id = {
            let slot = slots.get_mut(id);
            *slot.address_mut() = 0;
            *slot.detach_gen_mut() = generation;
            slot.tape_id()
        };
        let (ev_id, ev_tape_id, ev_gen, _) = self.quarantine[self.quarantine_pos];
        self.quarantine[self.quarantine_pos] = (id, tape_id, generation, address);
        self.quarantine_pos = (self.quarantine_pos + 1) % QCAP;
        // A ticket may outlive clear() and a same-tape-ID clone's recycled slot.
        (ev_id != 0
            && ev_gen != 0
            && self.id_chain(slots, ev_tape_id).any(|id| id == ev_id)
            && slots.get(ev_id).address() == 0
            && slots.get(ev_id).detach_gen() == ev_gen)
            .then_some(ev_id)
    }
}

pub(super) const CHECKPOINT_SLOTS: usize = 256;
pub(super) const CP_QUARANTINE_CAP: usize = 64;
const MAX_PREFIX_BLOCKS: usize = 1024;
const PREFIX_BLOCK_CAP: usize = 16;
pub(super) const MAX_LIMB_BLOCKS: usize = 8192;
pub(super) const LIMB_BLOCK_CAP: usize = 16;
pub(super) type LimbSlab = TwoTierSlab<[(f64, i64); LIMB_BLOCK_CAP], MAX_LIMB_BLOCKS>;

// Copyable snapshots own slab chains, never a heap allocation per value.
#[derive(Copy, Clone)]
pub(super) struct CheckpointValue {
    first: (f64, i64),
    pub(super) head: u32,
    pub(super) len: usize,
    special: f64,
    denom_inline: u128,
    pub(super) denom_len: usize,
}

impl CheckpointValue {
    pub(super) const ZERO: Self = Self {
        first: (0.0, 0),
        head: 0,
        len: 0,
        special: 0.0,
        denom_inline: 1,
        denom_len: 0,
    };

    pub(super) fn from_wide(value: &WideVal, storage: &mut LimbSlab) -> Self {
        let (limbs, special) = value.raw_parts();
        let (denom_inline, denom_words) = value.denom_parts();
        let mut result = Self {
            special,
            len: limbs.len(),
            denom_inline,
            denom_len: denom_words.len(),
            ..Self::ZERO
        };
        if let Some(&first) = limbs.first() {
            result.first = first;
        }
        let mut payload = limbs
            .iter()
            .copied()
            .skip(1)
            .chain(denom_words.iter().map(|&word| (0.0, word as i64)));
        let mut tail = 0;
        loop {
            let mut block = [(0.0, 0); LIMB_BLOCK_CAP];
            let mut count = 0;
            for dest in &mut block {
                let Some(item) = payload.next() else { break };
                *dest = item;
                count += 1;
            }
            if count == 0 {
                break;
            }
            let next = storage.allocate(block);
            if tail == 0 {
                result.head = next;
            } else {
                storage.link(tail, next);
            }
            tail = next;
        }
        result
    }

    pub(super) fn to_wide(self, storage: &LimbSlab) -> WideVal {
        let mut payload = storage
            .chain(self.head)
            .flat_map(|id| storage.get(id).iter().copied());
        let limbs = std::iter::once(self.first)
            .take(self.len.min(1))
            .chain(payload.by_ref().take(self.len.saturating_sub(1)));
        let mut inline = [(0.0, 0); 8];
        let mut overflow = Vec::new();
        if self.len <= 8 {
            for (dest, limb) in inline.iter_mut().zip(limbs) {
                *dest = limb;
            }
        } else {
            overflow.extend(limbs);
        }
        let words = payload
            .take(self.denom_len)
            .map(|(_, word)| word as u64)
            .collect();
        WideVal::from_raw_rational_parts(
            if self.len <= 8 {
                &inline[..self.len]
            } else {
                &overflow
            },
            self.special,
            self.denom_inline,
            words,
        )
    }

    pub(super) fn copy(self, storage: &mut LimbSlab) -> Self {
        Self {
            head: storage.copy_chain(self.head).0,
            ..self
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct CheckpointEntry {
    pub(super) last_wide: CheckpointValue,
    pub(super) sum_wide: CheckpointValue,
    last_bits: u64,
    sum_bits: u64,
}

impl CheckpointEntry {
    const ZERO: Self = Self {
        last_wide: CheckpointValue::ZERO,
        sum_wide: CheckpointValue::ZERO,
        last_bits: 0,
        sum_bits: 0,
    };
}

#[derive(Copy, Clone)]
pub(super) struct CheckpointSlot {
    pub(super) tape_id: u32,
    pub(super) address: usize,
    pub(super) detach_gen: u64,
    addr_next: u32,
    id_next: u32,
    pub(super) boundary: usize,
    pub(super) last_key: OpKey,
    pub(super) prefix_head: u32,
    rewound: bool,
    has_accum: bool,
}

impl CheckpointSlot {
    const EMPTY: Self = Self {
        tape_id: 0,
        address: 0,
        detach_gen: 0,
        addr_next: 0,
        id_next: 0,
        boundary: 0,
        last_key: (0, 0, 0, 0),
        prefix_head: 0,
        rewound: false,
        has_accum: false,
    };
}

pub(super) struct CheckpointTable {
    pub(super) slots: TwoTierSlab<CheckpointSlot, CHECKPOINT_SLOTS>,
    index: QuarantineRing<CP_QUARANTINE_CAP>,
    pub(super) prefixes: TwoTierSlab<[CheckpointEntry; PREFIX_BLOCK_CAP], MAX_PREFIX_BLOCKS>,
    pub(super) limbs: LimbSlab,
    // Plain suffixes use the caller's f64 reduction until the first wide
    // path. Reuse the slot's owner, clone and rollback identity.
    plain: BTreeMap<u32, Box<[f64]>>,
}

impl CheckpointTable {
    pub(super) const NEW: Self = Self {
        slots: TwoTierSlab::new(),
        index: QuarantineRing::NEW,
        prefixes: TwoTierSlab::new(),
        limbs: TwoTierSlab::new(),
        plain: BTreeMap::new(),
    };

    pub(super) fn find(&self, address: usize) -> Option<u32> {
        self.index.find(&self.slots, address)
    }

    pub(super) fn find_owned(
        &mut self,
        tape_id: u32,
        address: usize,
        has_alloc: bool,
    ) -> Option<u32> {
        if !has_alloc {
            return None;
        }
        let id = self.find(address)?;
        if self.slots.get(id).tape_id == tape_id {
            Some(id)
        } else {
            self.detach_foreign(id);
            None
        }
    }

    pub(super) fn id_chain(&self, tape_id: u32) -> impl Iterator<Item = u32> + '_ {
        self.index.id_chain(&self.slots, tape_id)
    }

    pub(super) fn lookup(
        &mut self,
        tape_id: u32,
        ops_prefix: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
    ) -> Option<u32> {
        let address = ops_prefix.as_ptr() as usize;
        let owned = self.find_owned(tape_id, address, has_alloc);
        let compatible = |id: &u32| {
            let slot = self.slots.get(*id);
            slot.boundary == ops_prefix.len() && slot.last_key == prefix_last_key(ops_prefix)
        };
        let id = if let Some(id) = owned {
            compatible(&id).then_some(id)
        } else if has_alloc && recover {
            // Prefer the original snapshot over later identical clone copies.
            self.id_chain(tape_id).filter(compatible).last()
        } else {
            None
        }?;
        self.relocate_slot(id, address);
        Some(id)
    }

    fn duplicate(&mut self, source: u32, address: usize) -> u32 {
        let mut slot = CheckpointSlot {
            address,
            detach_gen: 0,
            addr_next: 0,
            id_next: 0,
            ..*self.slots.get(source)
        };
        slot.prefix_head = self.prefixes.copy_chain(slot.prefix_head).0;
        let mut block = slot.prefix_head;
        while block != 0 {
            for entry in self.prefixes.get_mut(block) {
                entry.last_wide = entry.last_wide.copy(&mut self.limbs);
                entry.sum_wide = entry.sum_wide.copy(&mut self.limbs);
            }
            block = self.prefixes.next(block);
        }
        let id = self.slots.allocate(slot);
        if let Some(values) = self.plain.get(&source) {
            self.plain.insert(id, values.clone());
        }
        id
    }

    pub(super) fn copy_slot(&mut self, source: u32, address: usize) {
        let id = self.duplicate(source, address);
        self.index.insert_address(&mut self.slots, id);
        self.index.insert_id(&mut self.slots, id);
    }

    pub(super) fn release(&mut self, id: u32) {
        let slot = *self.slots.get(id);
        if slot.address != 0 {
            self.index.remove_address(&mut self.slots, id);
        }
        self.index.remove_id(&mut self.slots, id);
        self.plain.remove(&id);
        let mut head = slot.prefix_head;
        while head != 0 {
            let next = self.prefixes.next(head);
            for entry in *self.prefixes.get(head) {
                self.limbs.free_chain(entry.last_wide.head);
                self.limbs.free_chain(entry.sum_wide.head);
            }
            self.prefixes.free(head);
            head = next;
        }
        self.slots.free(id);
    }

    pub(super) fn detach_foreign(&mut self, id: u32) {
        if let Some(ev_id) = self.index.detach_foreign(&mut self.slots, id) {
            self.release(ev_id);
        }
    }

    pub(super) fn clear_address_for(&mut self, owner_tape_id: u32, address: usize) {
        if let Some(id) = self.find(address) {
            if self.slots.get(id).tape_id == owner_tape_id {
                self.release(id);
            } else {
                self.detach_foreign(id);
            }
        }
    }

    pub(super) fn clear(&mut self, tape_id: u32, address: usize, has_alloc: bool) {
        if let Some(id) = self.find_owned(tape_id, address, has_alloc) {
            self.release(id);
        }
    }

    pub(super) fn clear_id(&mut self, tape_id: u32) {
        loop {
            let id = self.id_chain(tape_id).next();
            let Some(id) = id else { break };
            self.release(id);
        }
    }

    pub(super) fn relocate_slot(&mut self, id: u32, address: usize) {
        self.slots.get_mut(id).detach_gen = 0;
        if self.slots.get(id).address != address {
            self.clear_address_for(self.slots.get(id).tape_id, address);
            if self.slots.get(id).address != 0 {
                self.index.remove_address(&mut self.slots, id);
            }
            self.slots.get_mut(id).address = address;
            self.index.insert_address(&mut self.slots, id);
        }
    }

    pub(super) fn relocate(&mut self, tape_id: u32, old_address: usize, address: usize) {
        if let Some(id) = self.find_owned(tape_id, old_address, true) {
            self.relocate_slot(id, address);
        }
    }

    pub(super) fn relocate_active(
        &mut self,
        tape_id: u32,
        previous: Option<usize>,
        address: usize,
    ) {
        if let Some(old) = previous
            && let Some(id) = self.index.previous_owner(&self.slots, tape_id, old)
        {
            self.relocate_slot(id, address);
        } else {
            self.clear_address_for(tape_id, address);
        }
    }

    pub(super) fn rewind(
        &mut self,
        tape_id: u32,
        address: usize,
        ops: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
        retired_mark: usize,
    ) {
        let len = ops.len();
        let owned = self.find_owned(tape_id, address, has_alloc);
        let id = owned.or_else(|| {
            (has_alloc && recover)
                .then(|| {
                    self.id_chain(tape_id).find(|&id| {
                        let slot = self.slots.get(id);
                        len < slot.boundary
                            || ((len == slot.boundary || retired_mark == slot.boundary)
                                && slot.last_key == prefix_last_key(&ops[..slot.boundary]))
                    })
                })
                .flatten()
        });
        if let Some(id) = id {
            self.relocate_slot(id, address);
            let slot = self.slots.get_mut(id);
            if slot.boundary == retired_mark {
                // Preserve explicit split sweeps unrelated to the old mark.
                self.release(id);
            } else if len == slot.boundary && slot.last_key == prefix_last_key(ops) {
                slot.rewound = true;
            } else if len <= slot.boundary {
                self.release(id);
            }
        }
    }

    fn entries(&self, head: u32) -> impl Iterator<Item = &CheckpointEntry> {
        self.prefixes
            .chain(head)
            .flat_map(|id| self.prefixes.get(id))
    }

    fn matching_seed(&self, id: u32, adjoints: &[f64]) -> Option<bool> {
        let slot = self.slots.get(id);
        if slot.prefix_head == 0 {
            return None;
        }
        let mut last = true;
        // Even a single rewound path may have gone through +0 + seed,
        // which turns a rounded −0 into +0 in the caller's accumulator.
        let mut sum = slot.has_accum || slot.rewound;
        for (entry, &value) in self.entries(slot.prefix_head).zip(adjoints) {
            last &= entry.last_bits == value.to_bits();
            // The retained prefix can still contain the last rounded −0
            // where the separately accumulated +0 + (−0) would be positive.
            sum &= entry.sum_bits == value.to_bits()
                || (entry.sum_bits == 0
                    && entry.last_bits == (-0_f64).to_bits()
                    && value.to_bits() == entry.last_bits);
        }
        // Rounded infinities can coincide: after rewinding prefer the path sum.
        let use_sum = sum && (slot.rewound || !last);
        (use_sum || last).then_some(use_sum)
    }

    pub(super) fn take(
        &mut self,
        tape_id: u32,
        address: usize,
        ops_prefix: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
        adjoints: &[f64],
    ) -> Option<Vec<WideVal>> {
        let owned = self.find_owned(tape_id, address, has_alloc);
        let compatible = |id: &u32| {
            let slot = self.slots.get(*id);
            slot.boundary == adjoints.len() && slot.last_key == prefix_last_key(ops_prefix)
        };
        let id = if let Some(id) = owned {
            if self.slots.get(id).boundary != adjoints.len() {
                return None;
            }
            id
        } else if has_alloc && recover {
            let mut candidates = self.id_chain(tape_id).filter(compatible);
            let mut plain = None;
            candidates
                .find(|&id| {
                    if self.slots.get(id).prefix_head == 0 {
                        plain = Some(id);
                        false
                    } else {
                        self.matching_seed(id, adjoints).is_some()
                    }
                })
                .or(plain)?
        } else {
            return None;
        };
        let slot = *self.slots.get(id);
        let result = compatible(&id)
            .then(|| self.matching_seed(id, adjoints))
            .flatten()
            .map(|use_sum| {
                self.entries(slot.prefix_head)
                    .take(slot.boundary)
                    .map(|entry| {
                        (if use_sum {
                            entry.sum_wide
                        } else {
                            entry.last_wide
                        })
                        .to_wide(&self.limbs)
                    })
                    .collect()
            });
        self.release(id);
        result
    }

    // A nonzero seed on entry to a new path is already part of this
    // sweep. Only resume a wide sum when the entire rounded prefix matches.
    pub(super) fn resume_mark(
        &mut self,
        tape_id: u32,
        prefix: &[OpRecord<f64>],
        recover: bool,
        adjoints: &[f64],
    ) -> Option<Vec<WideVal>> {
        let id = self.lookup(tape_id, prefix, true, recover)?;
        let slot = *self.slots.get(id);
        if !slot.rewound {
            return None;
        }
        if let Some(plain) = self.plain.get_mut(&id) {
            plain.fill(0.);
            return None;
        }
        let matching = self
            .matching_seed(id, adjoints)
            .is_some_and(|sum| sum || !slot.has_accum);
        let result = matching.then(|| {
            self.entries(slot.prefix_head)
                .take(slot.boundary)
                .map(|entry| entry.sum_wide.to_wide(&self.limbs))
                .collect()
        });
        self.release(id);
        result
    }

    pub(super) fn save(
        &mut self,
        tape_id: u32,
        address: usize,
        ops_prefix: &[OpRecord<f64>],
        recover: bool,
        bar: &[WideVal],
        adjoints: &[f64],
    ) {
        self.save_prefix(tape_id, address, ops_prefix, recover, Some(bar), adjoints);
    }

    pub(super) fn save_prefix(
        &mut self,
        tape_id: u32,
        address: usize,
        ops_prefix: &[OpRecord<f64>],
        recover: bool,
        bar: Option<&[WideVal]>,
        adjoints: &[f64],
    ) {
        let owned = self.find_owned(tape_id, address, true);
        let last_key = prefix_last_key(ops_prefix);
        let compatible = |id: &u32| {
            let slot = self.slots.get(*id);
            slot.boundary == adjoints.len() && slot.last_key == last_key && slot.rewound
        };
        let existing = if owned.is_some() {
            owned.filter(compatible)
        } else if recover {
            self.id_chain(tape_id).find(compatible)
        } else {
            None
        };
        let accumulate = existing.is_some();
        let id = if let Some(id) = existing {
            self.relocate_slot(id, address);
            id
        } else {
            self.clear_address_for(tape_id, address);
            let id = self.slots.allocate(CheckpointSlot {
                tape_id,
                address,
                boundary: adjoints.len(),
                last_key,
                ..CheckpointSlot::EMPTY
            });
            self.index.insert_address(&mut self.slots, id);
            self.index.insert_id(&mut self.slots, id);
            id
        };
        if bar.is_none() && self.slots.get(id).prefix_head == 0 {
            self.slots.get_mut(id).rewound = false;
            let Some(sum) = self.plain.get_mut(&id) else {
                self.plain
                    .insert(id, adjoints.iter().map(|&x| 0. + x).collect());
                return;
            };
            // Promote before an addition of finite seeds overflows. Keep
            // the caller's rounded sum as the key for the continuation.
            let overflow = sum.iter().zip(adjoints).fold(false, |found, (&s, &x)| {
                found | (s.is_finite() & x.is_finite() & !(s + x).is_finite())
            });
            if !overflow {
                for (s, x) in sum.iter_mut().zip(adjoints) {
                    *s += *x;
                }
                return;
            }
            OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
        }
        let previous = self.plain.remove(&id);
        if self.slots.get(id).prefix_head == 0 {
            let mut head = 0;
            let mut tail = 0;
            for _ in 0..adjoints.len().div_ceil(PREFIX_BLOCK_CAP) {
                let next = self
                    .prefixes
                    .allocate([CheckpointEntry::ZERO; PREFIX_BLOCK_CAP]);
                if tail == 0 {
                    head = next;
                } else {
                    self.prefixes.link(tail, next);
                }
                tail = next;
            }
            self.slots.get_mut(id).prefix_head = head;
        }
        let mut block = self.slots.get(id).prefix_head;
        for (i, &rounded) in adjoints.iter().enumerate() {
            let plain;
            let value = if let Some(values) = bar {
                &values[i]
            } else {
                plain = WideVal::from_f64(rounded);
                &plain
            };
            if i != 0 && i.is_multiple_of(PREFIX_BLOCK_CAP) {
                block = self.prefixes.next(block);
            }
            let entry = self
                .prefixes
                .get_mut(block)
                .get_mut(i % PREFIX_BLOCK_CAP)
                .unwrap();
            let sum = if accumulate {
                let mut sum = if let Some(previous) = &previous {
                    entry.sum_bits = previous[i].to_bits();
                    WideVal::from_f64(previous[i])
                } else {
                    entry.sum_wide.to_wide(&self.limbs)
                };
                sum.add_assign(value);
                Some(sum)
            } else {
                None
            };
            self.limbs.free_chain(entry.last_wide.head);
            self.limbs.free_chain(entry.sum_wide.head);
            entry.last_wide = CheckpointValue::from_wide(value, &mut self.limbs);
            entry.last_bits = rounded.to_bits();
            entry.sum_wide = if let Some(sum) = sum {
                CheckpointValue::from_wide(&sum, &mut self.limbs)
            } else {
                entry.last_wide.copy(&mut self.limbs)
            };
            entry.sum_bits = if accumulate {
                (f64::from_bits(entry.sum_bits) + rounded).to_bits()
            } else {
                (0. + rounded).to_bits()
            };
        }
        let slot = self.slots.get_mut(id);
        slot.rewound = false;
        slot.has_accum = accumulate;
    }

    // Explicit range sweeps can leave a continuation at a boundary other
    // than tape.mark. Validate the checkpoint's own endpoint.
    pub(super) fn saved_prefix(
        &mut self,
        tape_id: u32,
        ops: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
        destination: Option<usize>,
    ) -> Option<u32> {
        let owned = self.find_owned(tape_id, ops.as_ptr() as usize, has_alloc);
        let compatible = |id: u32| {
            let slot = self.slots.get(id);
            slot.tape_id == tape_id
                && slot.boundary <= ops.len()
                && slot.last_key == prefix_last_key(&ops[..slot.boundary])
        };
        if let Some(id) = owned {
            return compatible(id).then_some(id);
        }
        if !has_alloc || !recover {
            return None;
        }
        // A newly allocated clone can reuse the source's pre-reserve address.
        destination
            .and_then(|addr| self.find(addr))
            .filter(|&id| compatible(id))
            .or_else(|| self.id_chain(tape_id).filter(|&id| compatible(id)).last())
    }

    pub(super) fn snapshot_for_rollback(
        &mut self,
        tape_id: u32,
        ops: &[OpRecord<f64>],
        recover: bool,
    ) -> Option<u32> {
        let source = self.saved_prefix(tape_id, ops, true, recover, None)?;
        Some(self.duplicate(source, 0))
    }

    pub(super) fn discard_snapshot(&mut self, id: u32) {
        self.release(id);
    }

    pub(super) fn restore_snapshot(&mut self, saved: Option<u32>, tape_id: u32, address: usize) {
        if let Some(id) = saved {
            self.clear_address_for(tape_id, address);
            let slot = self.slots.get_mut(id);
            slot.tape_id = tape_id;
            slot.address = address;
            slot.detach_gen = 0;
            self.index.insert_address(&mut self.slots, id);
            self.index.insert_id(&mut self.slots, id);
        } else {
            self.clear(tape_id, address, true);
        }
    }
}

static CHECKPOINTS: Mutex<CheckpointTable> = Mutex::new(CheckpointTable::NEW);

// Tracking plain prefix sums must not enable per-operation jet metadata.
// Both representations share one checkpoint table and follow a moved tape.
static PLAIN_PREFIXES: AtomicBool = AtomicBool::new(false);

pub(super) fn plain_prefixes() -> bool {
    PLAIN_PREFIXES.load(Ordering::Acquire)
}

pub(super) fn checkpoints() -> MutexGuard<'static, CheckpointTable> {
    OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
    checkpoint_storage()
}

pub(super) fn checkpoint_storage() -> MutexGuard<'static, CheckpointTable> {
    if !plain_prefixes() {
        PLAIN_PREFIXES.store(true, Ordering::Release);
    }
    #[cfg(test)]
    DIRECTORY_LOCKS.fetch_add(1, Ordering::Release);
    CHECKPOINTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl_indexed_slot!(CheckpointSlot);

#[test]
fn denominator_word_count_crosses_u16_boundary() {
    let words = vec![1_u64; 1 << 16];
    let input = WideVal::from_raw_rational_parts(&[(0.5, 4_194_241)], 0., 1, words);
    let mut store = checkpoints();
    let saved = CheckpointValue::from_wide(&input, &mut store.limbs);
    let value = saved.to_wide(&store.limbs);
    store.limbs.free_chain(saved.head);
    assert_eq!(input.raw_parts(), value.raw_parts());
    assert_eq!(input.denom_parts(), value.denom_parts());
}

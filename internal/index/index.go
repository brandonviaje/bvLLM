// Package index tracks which prompt prefixes each backend probably holds in its KV cache.
package index

import (
	"container/list"
	"encoding/binary"
	"hash/fnv"
	"slices"
	"sync"
)

// BlockSize is the number of prompt bytes per block. 64 bytes is about 16 tokens, vLLM's default block size.
const BlockSize = 64

// BlockHashes returns one chained hash per full block: hashes[i] = H(hashes[i-1], block i)
func BlockHashes(prompt string) []uint64 {
	n := len(prompt) / BlockSize // calculate full Block amt
	hashes := make([]uint64, 0, n)

	for i := range n {
		block := prompt[i*BlockSize : (i+1)*BlockSize]
		h := fnv.New64a()

		if i > 0 {
			var buf [8]byte
			binary.LittleEndian.PutUint64(buf[:], hashes[i-1])
			h.Write(buf[:])
		}

		h.Write([]byte(block))
		hashes = append(hashes, h.Sum64())
	}
	return hashes
}

type lru struct {
	order *list.List
	elems map[uint64]*list.Element
}

// Index tracks which backends hold which blocks, with an LRU per backend.
type Index struct {
	mu       sync.RWMutex
	capacity int                            // most blocks remembered per backend
	holders  map[uint64]map[string]struct{} // block hash -> names of backends holding it
	lrus     map[string]*lru
}

// New returns an empty Index that holds up to capacity blocks per backend (KV cache tokens ÷ 16).
func New(capacity int) *Index {
	// catch if someone makes index with negative capacity
	if capacity < 0 {
		capacity = 0
	}

	return &Index{
		capacity: capacity,
		holders:  make(map[uint64]map[string]struct{}),
		lrus:     make(map[string]*lru),
	}
}

// Match reports how many leading blocks of hashes each backend holds; a hit needs an unbroken prefix.
func (ix *Index) Match(hashes []uint64) map[string]int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()

	result := make(map[string]int)

	for i, h := range hashes {
		backends := ix.holders[h]

		for backend := range backends {
			if i == 0 {
				result[backend] = 1
			} else if result[backend] == i {
				result[backend]++
			}
		}
	}

	return result
}

// Insert marks hashes as held by backend, touching them last to first so prefix heads are evicted last.
func (ix *Index) Insert(backend string, hashes []uint64) {
	ix.mu.Lock()
	defer ix.mu.Unlock()

	l := ix.lrus[backend] // get backends LRU

	// create LRU for this backend if not found
	if l == nil {
		l = &lru{
			order: list.New(),
			elems: make(map[uint64]*list.Element),
		}
		ix.lrus[backend] = l
	}

	for _, h := range slices.Backward(hashes) {

		// check whether hash exists
		if elem, exists := l.elems[h]; exists {
			l.order.MoveToFront(elem)
		} else {
			// add new hash to LRU
			elem := l.order.PushFront(h)
			l.elems[h] = elem

			// add backend to hash holder set
			set := ix.holders[h]

			if set == nil {
				set = make(map[string]struct{})
				ix.holders[h] = set
			}

			set[backend] = struct{}{}
		}
	}

	// evict LRU blocks if over capacity
	for l.order.Len() > ix.capacity {
		oldest := l.order.Back()
		oldHash := oldest.Value.(uint64)

		l.order.Remove(oldest)
		delete(l.elems, oldHash)

		// remove this backend from holder set
		set := ix.holders[oldHash]
		delete(set, backend)

		// remove empty holder sets
		if len(set) == 0 {
			delete(ix.holders, oldHash)
		}
	}
}

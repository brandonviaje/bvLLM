// Package index tracks which prompt prefixes each backend probably holds in its KV cache.
package index

import (
	"encoding/binary"
	"hash/fnv"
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

// Index tracks which backends hold which blocks, with an LRU per backend. TODO(week 2): see TODO.md.
type Index struct {
	capacity int // most blocks remembered per backend
}

// New returns an empty Index that holds up to capacity blocks per backend (KV cache tokens ÷ 16).
func New(capacity int) *Index {
	return &Index{capacity: capacity}
}

// Match reports how many leading blocks of hashes each backend holds; a hit needs an unbroken prefix.
func (ix *Index) Match(hashes []uint64) map[string]int {
	return nil // TODO(week 2)
}

// Insert marks hashes as held by backend, touching them last to first so prefix heads are evicted last.
func (ix *Index) Insert(backend string, hashes []uint64) {
	// TODO(week 2)
}

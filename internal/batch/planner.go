// Package batch plans "LLM over a table" jobs, ordering rows and fields so prompts share cached prefixes.
package batch

import (
	"encoding/csv"
	"errors"
	"io"
	"strings"
)

// ErrNotImplemented is returned by OptimizedPlan until you write it.
var ErrNotImplemented = errors.New("not implemented yet (see internal/batch/planner.go)")

// Job is an instruction to run once per row of a table.
type Job struct {
	Instruction string     // e.g. "Classify this product review as positive, negative or neutral."
	Columns     []string   // column names, in table order
	Rows        [][]string // one value per column
}

// Prompt is one row's rendered prompt.
type Prompt struct {
	Row  int // index into Job.Rows, to put results back in table order
	Text string
}

// Render builds a row's prompt: the instruction, then one "column: value" line per field, in the given order.
func (j Job) Render(row int, order []int) string {
	var sb strings.Builder
	sb.WriteString(j.Instruction)
	sb.WriteString("\n\n")
	for _, c := range order {
		sb.WriteString(j.Columns[c])
		sb.WriteString(": ")
		sb.WriteString(j.Rows[row][c])
		sb.WriteByte('\n')
	}
	return sb.String()
}

// TableOrder is the table's own column order: 0, 1, 2, ...
func (j Job) TableOrder() []int {
	order := make([]int, len(j.Columns))
	for i := range order {
		order[i] = i
	}
	return order
}

// NaivePlan renders rows and fields in table order: the baseline OptimizedPlan has to beat.
func NaivePlan(j Job) []Prompt {
	order := j.TableOrder()
	out := make([]Prompt, len(j.Rows))
	for i := range j.Rows {
		out[i] = Prompt{Row: i, Text: j.Render(i, order)}
	}
	return out
}

// OptimizedPlan orders the job's prompts for prefix reuse. TODO(week 3): see TODO.md.
func OptimizedPlan(j Job) ([]Prompt, error) {
	return nil, ErrNotImplemented
}

// Reuse is the fraction of prompt bytes shared with the previous prompt: a quick offline proxy for cache hits.
func Reuse(ps []Prompt) float64 {
	var shared, total int
	for i, p := range ps {
		total += len(p.Text)
		if i > 0 {
			shared += commonPrefixLen(ps[i-1].Text, p.Text)
		}
	}
	if total == 0 {
		return 0
	}
	return float64(shared) / float64(total)
}

func commonPrefixLen(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// ReadCSV reads a table with a header row into a Job.
func ReadCSV(r io.Reader, instruction string) (Job, error) {
	recs, err := csv.NewReader(r).ReadAll()
	if err != nil {
		return Job{}, err
	}
	if len(recs) < 2 {
		return Job{}, errors.New("csv needs a header row and at least one data row")
	}
	return Job{Instruction: instruction, Columns: recs[0], Rows: recs[1:]}, nil
}

package batch

import (
	"strings"
	"testing"
)

const reviews = `category,product,review
shoes,trail runner,too small
shoes,trail runner,great grip
kitchen,kettle,stopped working
`

func TestNaivePlanKeepsTableOrder(t *testing.T) {
	j, err := ReadCSV(strings.NewReader(reviews), "Classify the sentiment.")
	if err != nil {
		t.Fatal(err)
	}
	ps := NaivePlan(j)
	want := "Classify the sentiment.\n\ncategory: shoes\nproduct: trail runner\nreview: too small\n"
	if len(ps) != 3 || ps[0].Row != 0 || ps[0].Text != want {
		t.Fatalf("NaivePlan()[0] = %+v, want row 0 with text %q", ps[0], want)
	}
}

func TestReuse(t *testing.T) {
	ps := []Prompt{{Text: "abcd"}, {Text: "abxy"}}
	if got := Reuse(ps); got != 0.25 { // "ab" shared, out of 8 bytes in all
		t.Fatalf("Reuse = %v, want 0.25", got)
	}
}

// TODO(week 3): TestOptimizedPlanReusesMore: on a realistic table, Reuse(OptimizedPlan) should beat Reuse(NaivePlan)

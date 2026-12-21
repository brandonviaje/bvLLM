// Command benchplot draws p50 and p99 TTFT against request rate from a sweep's summary.csv, as an SVG.
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
)

// theme holds the colors for one background; series colors follow the policy, never its rank.
type theme struct {
	surface, ink, ink2, grid, axis string
	series                         []string
}

var themes = map[string]theme{
	"light": {"#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2",
		[]string{"#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"}},
	"dark": {"#191919", "#efefef", "#9c9c9c", "#303030", "#474747",
		[]string{"#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"}},
}

// knownPolicies fixes each policy's color slot, so adding a policy never repaints the others.
var knownPolicies = []string{"round-robin", "least-loaded", "sticky", "predicted-ttft"}

type point struct{ rate, p50, p99 float64 }

func main() {
	in := flag.String("in", "", "a sweep's summary.csv")
	out := flag.String("out", "ttft-vs-rate.svg", "SVG file to write")
	themeName := flag.String("theme", "light", "light or dark")
	note := flag.String("note", "fakellm, 3 replicas, multi-turn chat, same traffic for every policy", "subtitle describing the setup")
	flag.Parse()

	th, ok := themes[*themeName]
	if !ok || *in == "" {
		log.Fatal("usage: benchplot -in summary.csv [-out chart.svg] [-theme light|dark]")
	}
	series, order, err := readSummary(*in)
	if err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(*out, []byte(render(series, order, th, *note)), 0o644); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("wrote %s (%d policies)\n", *out, len(order))
}

// readSummary groups summary.csv rows by policy, ordered known policies first, then by first appearance.
func readSummary(path string) (map[string][]point, []string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, nil, err
	}
	if len(rows) < 2 {
		return nil, nil, fmt.Errorf("%s has no runs", path)
	}
	col := map[string]int{}
	for i, name := range rows[0] {
		col[name] = i
	}
	for _, name := range []string{"policy", "rate", "ttft_p50_ms", "ttft_p99_ms"} {
		if _, ok := col[name]; !ok {
			return nil, nil, fmt.Errorf("%s: missing column %q", path, name)
		}
	}
	series := map[string][]point{}
	var seen []string
	for _, r := range rows[1:] {
		rate, err1 := strconv.ParseFloat(r[col["rate"]], 64)
		p50, err2 := strconv.ParseFloat(r[col["ttft_p50_ms"]], 64)
		p99, err3 := strconv.ParseFloat(r[col["ttft_p99_ms"]], 64)
		if err1 != nil || err2 != nil || err3 != nil || p50 <= 0 || p99 <= 0 {
			continue
		}
		name := r[col["policy"]]
		if _, ok := series[name]; !ok {
			seen = append(seen, name)
		}
		series[name] = append(series[name], point{rate, p50, p99})
	}
	var order []string
	for _, name := range knownPolicies {
		if _, ok := series[name]; ok {
			order = append(order, name)
		}
	}
	for _, name := range seen {
		if !slices.Contains(order, name) {
			order = append(order, name)
		}
	}
	for _, name := range order {
		slices.SortFunc(series[name], func(a, b point) int { return int(math.Copysign(1, a.rate-b.rate)) })
	}
	return series, order, nil
}

// colorFor returns a policy's fixed slot color; policies past the palette fall back to the last slot.
func colorFor(name string, order []string, th theme) string {
	slot := slices.Index(knownPolicies, name)
	if slot < 0 {
		slot = len(knownPolicies) + slices.Index(order, name)
	}
	return th.series[min(slot, len(th.series)-1)]
}

// msLabel formats a tick value: 300 ms, 1 s, 30 s.
func msLabel(ms float64) string {
	if ms < 1000 {
		return fmt.Sprintf("%g ms", ms)
	}
	return fmt.Sprintf("%g s", ms/1000)
}

func render(series map[string][]point, order []string, th theme, note string) string {
	const (
		width, height = 800.0, 400.0
		left, top     = 64.0, 132.0
		plotW, plotH  = 250.0, 196.0
		labelRoom     = 96.0 // space right of each plot for the direct labels
		gap           = 28.0
	)
	font := `font-family="system-ui, -apple-system, 'Segoe UI', sans-serif"`

	// one y scale for both panels, so p50 and p99 compare honestly; log because overload is 100x slower
	var rates, values []float64
	for _, name := range order {
		for _, p := range series[name] {
			rates = append(rates, p.rate)
			values = append(values, p.p50, p.p99)
		}
	}
	ticks := []float64{10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000}
	lo, hi := ticks[0], ticks[len(ticks)-1]
	for _, t := range ticks {
		if t <= slices.Min(values) {
			lo = t
		}
	}
	for _, t := range slices.Backward(ticks) {
		if t >= slices.Max(values) {
			hi = t
		}
	}
	slices.Sort(rates)
	rates = slices.Compact(rates)
	rMin, rMax := rates[0], rates[len(rates)-1]
	if rMin == rMax {
		rMin, rMax = rMin-0.5, rMax+0.5
	}
	y := func(ms float64) float64 {
		return top + plotH - (math.Log10(ms)-math.Log10(lo))/(math.Log10(hi)-math.Log10(lo))*plotH
	}

	var b strings.Builder
	fmt.Fprintf(&b, `<svg xmlns="http://www.w3.org/2000/svg" width="%g" height="%g" viewBox="0 0 %g %g" %s>`+"\n", width, height, width, height, font)
	fmt.Fprintf(&b, `<rect width="%g" height="%g" rx="8" fill="%s"/>`+"\n", width, height, th.surface)
	fmt.Fprintf(&b, `<text x="%g" y="36" font-size="18" font-weight="600" fill="%s">Time to first token as load grows</text>`+"\n", left, th.ink)
	fmt.Fprintf(&b, `<text x="%g" y="58" font-size="13" fill="%s">%s. Log scale.</text>`+"\n", left, th.ink2, note)

	// legend: a short line in the series color, name in text ink
	lx := left
	for _, name := range order {
		c := colorFor(name, order, th)
		fmt.Fprintf(&b, `<line x1="%g" y1="84" x2="%g" y2="84" stroke="%s" stroke-width="2"/><circle cx="%g" cy="84" r="4" fill="%s"/>`+"\n", lx, lx+18, c, lx+9, c)
		fmt.Fprintf(&b, `<text x="%g" y="88" font-size="13" fill="%s">%s</text>`+"\n", lx+26, th.ink2, name)
		lx += 26 + float64(len(name))*7.5 + 24
	}

	panels := []struct {
		title string
		pick  func(point) float64
	}{
		{"p50 (typical request)", func(p point) float64 { return p.p50 }},
		{"p99 (slowest 1%)", func(p point) float64 { return p.p99 }},
	}
	for i, panel := range panels {
		x0 := left + float64(i)*(plotW+labelRoom+gap)
		x := func(rate float64) float64 { return x0 + (rate-rMin)/(rMax-rMin)*plotW }
		fmt.Fprintf(&b, `<text x="%g" y="%g" font-size="14" font-weight="600" fill="%s">%s</text>`+"\n", x0, top-16, th.ink, panel.title)

		// hairline gridlines at each tick; labels only on the first panel since the scale is shared
		for _, t := range ticks {
			if t < lo || t > hi {
				continue
			}
			fmt.Fprintf(&b, `<line x1="%g" y1="%.1f" x2="%g" y2="%.1f" stroke="%s" stroke-width="1"/>`+"\n", x0, y(t), x0+plotW, y(t), th.grid)
			if i == 0 {
				fmt.Fprintf(&b, `<text x="%g" y="%.1f" font-size="12" text-anchor="end" fill="%s" style="font-variant-numeric: tabular-nums">%s</text>`+"\n", x0-8, y(t)+4, th.ink2, msLabel(t))
			}
		}
		fmt.Fprintf(&b, `<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="1"/>`+"\n", x0, top+plotH, x0+plotW, top+plotH, th.axis)
		for _, r := range rates {
			fmt.Fprintf(&b, `<text x="%.1f" y="%g" font-size="12" text-anchor="middle" fill="%s">%g</text>`+"\n", x(r), top+plotH+18, th.ink2, r)
		}
		fmt.Fprintf(&b, `<text x="%g" y="%g" font-size="12" text-anchor="middle" fill="%s">new chat sessions per second</text>`+"\n", x0+plotW/2, top+plotH+40, th.ink2)

		type endLabel struct {
			name string
			y    float64
		}
		var labels []endLabel
		for _, name := range order {
			pts := series[name]
			c := colorFor(name, order, th)
			var path []string
			for _, p := range pts {
				path = append(path, fmt.Sprintf("%.1f,%.1f", x(p.rate), y(panel.pick(p))))
			}
			fmt.Fprintf(&b, `<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`+"\n", strings.Join(path, " "), c)
			for _, p := range pts {
				fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>`+"\n", x(p.rate), y(panel.pick(p)), c, th.surface)
			}
			last := pts[len(pts)-1]
			labels = append(labels, endLabel{name, y(panel.pick(last))})
		}

		// direct labels at the line ends, pushed apart so they never overlap
		slices.SortFunc(labels, func(a, b endLabel) int { return int(math.Copysign(1, a.y-b.y)) })
		for j := 1; j < len(labels); j++ {
			labels[j].y = max(labels[j].y, labels[j-1].y+15)
		}
		for _, l := range labels {
			fmt.Fprintf(&b, `<text x="%g" y="%.1f" font-size="12" fill="%s">%s</text>`+"\n", x0+plotW+10, l.y+4, th.ink, l.name)
		}
	}
	b.WriteString("</svg>\n")
	return b.String()
}

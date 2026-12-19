package main

import "testing"

func TestParseWindowSize(t *testing.T) {
	w, h, err := parseWindowSize("1920x1080")
	if err != nil {
		t.Fatal(err)
	}
	if w != 1920 || h != 1080 {
		t.Fatalf("parseWindowSize = %dx%d, want 1920x1080", w, h)
	}
}

func TestParseWindowSizeRejectsInvalidValues(t *testing.T) {
	for _, value := range []string{"", "1920", "0x1080", "1920x0", "1920xx1080", "wide x high"} {
		if _, _, err := parseWindowSize(value); err == nil {
			t.Fatalf("parseWindowSize(%q) succeeded", value)
		}
	}

}

func TestScaleMouseCoordinate(t *testing.T) {
	tests := []struct {
		value, remote, local, want int
	}{
		{0, 1080, 1065, 0},
		{1064, 1080, 1065, 1079},
		{500, 1080, 1065, 507},
		{500, 1080, 1080, 500},
	}
	for _, tt := range tests {
		if got := scaleMouseCoordinate(tt.value, tt.remote, tt.local); got != tt.want {
			t.Errorf("scaleMouseCoordinate(%d, %d, %d) = %d, want %d",
				tt.value, tt.remote, tt.local, got, tt.want)
		}
	}
}

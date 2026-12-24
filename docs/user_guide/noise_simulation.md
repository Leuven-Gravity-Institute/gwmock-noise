# Advanced: Noise simulation

For CLI and Python snippets see [Minimal usage](minimal_usage.md).

This page details every configuration option, simulator variant, and output
format in `gwmock-noise`.

## Quick example (CLI, TOML)

Create a configuration file, for example:

```toml
# examples/noise_config_example.toml
detectors = ["H1", "L1"]
duration = 4.0
sampling_frequency = 4096.0

[[components]]
simulator = "white"

[[components]]
simulator = "spectral_lines"
lines = [{ frequency = 60.0, amplitude = 1.0e-3 }]

[output]
directory = "./output"
prefix = "noise"

seed = 42
```

Then run:

```bash
gwmock-noise simulate examples/noise_config_example.toml
```

This will create one NumPy strain artifact plus one JSON metadata sidecar per
detector in the configured output directory (for example `output/noise_H1.npy`
and `output/noise_H1.json`). The JSON file describes the produced artifact; the
strain samples live in the `.npy` file and `SimulationResult.output_paths`
points to that real data artifact.

## Configuration

Noise simulations are configured with a Pydantic model
`gwmock_noise.NoiseConfig`. When using the CLI, the configuration is loaded from
TOML, YAML, or JSON into the same model.

Supported top-level fields:

| Field                | Type                   | Description                                                                                           |
| -------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------- |
| `detectors`          | `list[str]`            | Names of detectors to simulate (for example `H1`, `L1`)                                               |
| `duration`           | `float`                | Duration of the realization in seconds (`> 0`)                                                        |
| `sampling_frequency` | `float`                | Sampling frequency in Hz (`> 0`)                                                                      |
| `components`         | `list[str \| mapping]` | Ordered simulator components; each entry is a simulator name or mapping                               |
| `output.directory`   | `path`                 | Output directory for generated files                                                                  |
| `output.prefix`      | `str`                  | Prefix for output file names; may not contain `/`, `\`, or `:` (default: `noise`)                     |
| `output.format`      | `str`                  | Artifact format written by `run(config)`: `npy` (default), `gwf`, or `hdf5`                           |
| `output.gps_start`   | `float`                | GPS start time used for timestamped formats such as `gwf` and `hdf5`                                  |
| `output.channel`     | `str`                  | Channel name for `gwf` and `hdf5` output, assembled as `{detector}:{channel}` (default: `MOCK_NOISE`) |
| `output.channels`    | `dict[str, str]`       | Per-detector full channel names (e.g. `{"H1": "H1:STRAIN_NOISE"}`); overrides `channel` when set      |
| `seed`               | `int` or `null`        | Optional random seed for reproducibility                                                              |

### Output formats

`npy` writes one bare array per detector, plus the JSON sidecar every format
writes. Neither carries the epoch: the sidecar records the duration and the
sampling frequency but not `gps_start`, so a reader can recover the sample
spacing and not the absolute time. `gwf` writes frame files, for pipelines that
read frames. `hdf5` writes one file per detector carrying the samples together
with the epoch, the sample interval, the channel and the unit, so a reader does
not need to be told the grid separately; GWpy reads these files directly. `hdf5`
needs no extra: with h5py installed (the `hdf5` extra) it is used, and without
it gwmock-data's own HDF5 writer writes the same layout.

Detector, channel and prefix names may not contain `/` or `\`, nor any character
Windows reserves in a file name: `< > " | ? *`, and anything below `0x20`, which
includes newline and tab. Detector and prefix names may not contain `:` either.
A channel may carry one colon, and only one: a resolved channel is `IFO:name` by
convention, and that prefix is dropped when the channel enters a frame name. A
detector or channel may not be empty.

Two different reasons sit behind that list. `/` is a group separator inside an
HDF5 file, so a channel carrying one writes the data into a nested group instead
of the dataset the reader looks for. The rest cannot appear in a file name on at
least one supported platform -- and they are refused **everywhere**, not only on
Windows, so that the same configuration stays valid wherever it is run.

An empty prefix is accepted, but note that it does not remove the separator: the
artifacts are named `_H1.npy` and `_H1.json`, not `H1.npy`. Two detectors may
also not compose the same artifact name -- `H1` and `h1` differ as strings and
name one file on macOS and Windows -- and a detector may not be repeated. Those
two are checked by the simulator and by the frame writer as well as by the
config, since a configuration can be built in ways that skip validation.

Channel names are checked for the formats that use the channel: `npy` writes a
bare array and never reads it, so a channel is not restricted there. **Detector
and prefix names are checked for every format**, because both become part of a
file name whatever the format is -- and of the JSON sidecar's name too.

`gps_start` and `duration` must be **whole seconds** for `gwf` and `hdf5`, whose
artifact names carry both -- `H-H1_MOCK_NOISE_1187008512-4096.gwf`, following
the observatory convention. They previously accepted sub-second values and
encoded them as `100p25`, which gave two times that round alike -- `1.0` and
`1.0000001`, say -- the same name: the second run silently overwrote the first.
`npy` is unaffected, since its name carries no time at all, so a fractional
duration there collides with nothing.

The simulator checks the same rule again before it generates anything, for every
output format -- a config can be constructed in ways that skip validation, and a
check made while writing would leave the artifacts already written behind. That
second check covered HDF5 alone at first, which left the bypass open for `npy`
and `gwf`: a detector named `H1/A` wrote `noise_H1/A.npy` when that directory
happened to exist, reporting success for a path below the output directory the
run was given.

HDF5 artifacts are named for the detector -- `H-H1_1000000000-4.hdf5` -- rather
than for the channel as frames are. The channel is stored inside the file. Two
reasons: a channel can contain characters that are not valid in a file name on
every platform this runs on, and escaping them made two distinct channels
collide onto one name, silently losing a detector's data.

For integration with the upstream `gwmock` package, the same structure can be
nested under a `noise` key inside a larger configuration file. In that case the
CLI still works; it automatically looks for a `noise` section if present.

## Component composition

`NoiseConfig.components` is the extension point for built-in simulations. Each
entry is either a string shorthand such as `"white"` or a mapping with a
`simulator` name plus simulator-specific options.

Components are evaluated in order and combined additively, so users can build a
simulation from whichever parts they need without editing the top-level schema.
For example, colored background noise, spectral lines, and glitches can live in
one config:

```toml
detectors = ["H1", "L1"]
duration = 8.0
sampling_frequency = 4096.0
seed = 42

[[components]]
simulator = "colored"
psd_file = "ET_D_psd"

[[components]]
simulator = "spectral_lines"
lines = [{ frequency = 60.0, amplitude = 1.0e-3 }]

[[components]]
simulator = "glitches"
models = [
  { kind = "blip", rate = 0.25, width = 0.01, amplitude_distribution = { distribution = "lognormal", mean = 0.5, std = 0.0 } }
]
```

By default every glitch model runs an independent Poisson process per detector,
so event times and waveforms are uncorrelated between detectors and `rate` is
the event rate seen by each individual detector. A model given a `network`
specification instead shares one process, and one waveform per event, across the
detectors it applies to — see
[Network-coherent glitches](#network-coherent-glitches), where `rate` means
something different. The metadata sidecar reports, for each model, the total
number of injected events (`count`) plus a per-detector breakdown
(`count_by_detector`).

A glitch whose waveform runs past the end of a streamed chunk has its remainder
carried into the next chunk and replayed in event order, so the injected glitch
series is identical, sample for sample, to a single generate call of the same
total duration; a tail is dropped only when it overflows the final chunk, where
the data window ends.

### Scoping a model to some interferometers

A model applies to every interferometer in the run unless it says otherwise.
`detectors` says otherwise: one name or a list of them, and the model then
injects only there. That is what lets a single configuration describe a network
whose instruments differ — a 10 km triangle and a 15 km 2L do not share a noise
curve, so they cannot share a `psd_file` — and what lets rates differ per
interferometer, which is what the instruments actually do: in O3,
`Fast_Scattering` fired about 29 times more often in L1 than in H1.

```toml
detectors = ["ET1_SARD", "ET2_SARD", "ET3_SARD", "ET1_2L_ALIGNED_SARD", "ET2_2L_ALIGNED_EMR"]

[[components]]
simulator = "glitches"
models = [
  { kind = "blip", rate = 0.2, width = 0.01, psd_file = "ET_10_full_cryo_psd", snr = 20.0, detectors = ["ET1_SARD", "ET2_SARD", "ET3_SARD"], amplitude_distribution = { distribution = "lognormal", mean = 1.0, std = 0.0 } },
  { kind = "blip", rate = 0.2, width = 0.01, psd_file = "ET_15_full_cryo_psd", snr = 20.0, detectors = ["ET1_2L_ALIGNED_SARD", "ET2_2L_ALIGNED_EMR"], amplitude_distribution = { distribution = "lognormal", mean = 1.0, std = 0.0 } },
]
```

The sidecar records each model's `detectors`, `null` meaning all of them, so a
run says which interferometers a model applied to rather than leaving it to be
inferred from the configuration that produced it.

**A configuration that does not say what every interferometer gets is refused,
not run.** Before selectors existed a single `psd_file` colored the whole
network, so the configuration above — written with one model — applied the 10 km
curve to the 15 km instruments as well, and the run succeeded silently: SNRs
23–44% away from the 20 that was asked for, varying with glitch morphology, with
nothing in the output or the logs to say so. Three cases now raise a
`ValueError` naming the interferometers involved:

- **An interferometer no model claims.** Its strain would be written without
  glitches while the rest of the network carries them. Where that is the intent,
  say it in the configuration: give it a model with `rate = 0.0`.
- **Two coloring PSDs claiming one interferometer.** An interferometer has one
  noise floor; two models coloring it against different curves disagree about
  what instrument it is. Models with no `psd_file` impose no floor and are not
  part of this.
- **A selector naming an interferometer the run does not have** — a typo or a
  leftover from another network, whose model would never fire.

A model written without `detectors` still applies to every interferometer, so an
existing configuration keeps its meaning exactly, and a run whose models are all
unscoped covers the network by construction.

### The glitch truth catalogue

Counts say how many glitches went in; the truth catalogue says which ones, and
that is what a detection-efficiency curve, a classifier's training labels or a
veto study needs. Every injected event is recorded as it fires, under
`glitches.catalogue` in the metadata sidecar and on the simulator itself as
`InjectGlitches.glitch_events` (the whole run) and
`InjectGlitches.segment_glitch_events` (just the chunk generated last):

```json
{
    "event_id": "H1-0-3",
    "detector": "H1",
    "model_index": 0,
    "kind": "deepextractor",
    "glitch_class": "Koi_Fish",
    "gps_start_time": 1256655661.5,
    "gps_peak_time": 1256655662.47,
    "duration_seconds": 2.0,
    "n_samples": 8192,
    "segment_index": 10,
    "sample_index": 1638,
    "target_snr": 8.0,
    "realized_snr": 8.0,
    "amplitude": 1.0
}
```

**`gps_start_time` is where the waveform starts, not where it peaks.** The
Poisson process draws the time of the waveform's _first sample_, so for a 2 s
DeepExtractor reconstruction the visible transient sits about a second later;
`gps_peak_time` is the largest-|strain| sample of the same waveform. Cutting an
analysis window around the wrong one of the two misses the glitch. The sidecar
carries the same statement in `glitches.catalogue.time_convention`, and a
one-line description of every column in `glitches.catalogue.columns`.

`target_snr` is the optimal SNR the draw was calibrated to, before the amplitude
multiplier; `realized_snr` is what the injected samples actually carry against
the PSD they were colored with. They differ by `amplitude`, and both are `null`
for a model with no PSD, which has no SNR to report.

A row is written where a glitch _starts_, so a waveform straddling a chunk
boundary appears once, at its true time, in the chunk holding its first sample —
the carried-over tail adds samples to the next chunk but no second row. A
streamed run and a single generate call of the same total duration therefore
produce the same catalogue, and it replays exactly for a fixed (version, config,
seed) just as the strain does.

Times are GPS: `output.gps_start` is the epoch of the first sample, and each
generated segment advances it by its own duration. A caller driving
`InjectGlitches` directly can pass `gps_start=` or assign it per segment; it
defaults to `0.0`, which makes the catalogue's times seconds from the start of
the run.

Assigning `gps_start` half a sample or more away from where the previous segment
ended is read as a gap: the tails of waveforms still running at that boundary
are dropped. A caller that draws every sample in between itself but labels
segments by an exact epoch off its sample grid (segments separated by gaps that
are not a whole number of samples, for instance) calls `relabel_gps_start(t)`
instead, which times the next segment's rows from `t` and keeps the tails.

### Parametric glitch models

Two built-in models are described analytically rather than drawn from data:

- **`blip`** — a short, broadband burst: white-noise carrier under a Gaussian
  envelope whose full width at half maximum is `width` seconds. It approximates
  the common "blip" transient (a brief, roughly symmetric broadband tick) and,
  uncolored, has a flat spectrum. Parameter: `width`.
- **`scattered_light`** — an arch-shaped chirp modelling light scattered off a
  slowly moving surface: a Gaussian-enveloped sinusoid whose instantaneous
  frequency arches up and back down over the event as
  `peak_frequency * |sin(pi t / duration)| ** arch_exponent`. This reproduces
  the stacked "arches" seen in scattered-light glitches. Parameters: `duration`,
  `peak_frequency`, `arch_exponent`, `phase`.

Both draw their overall amplitude from `amplitude_distribution` and are, by
default, defined purely by these parameters (no detector noise floor enters).
See the next section to shape either against a target PSD.

### Optional PSD coloring

By default `blip` is a spectrally flat (white-noise) burst and `scattered_light`
is a deterministic arch chirp. Both accept an optional `psd_file` that shapes
the waveform's spectrum by `sqrt(PSD)` inside the analysis band
(`low_frequency_cutoff`, `high_frequency_cutoff`), so the glitch sits in a
realistic noise floor. When a target `snr` is also given, the waveform is
rescaled so its optimal SNR against that PSD equals `snr` (the
`amplitude_distribution` then scales on top); `snr` requires `psd_file`. Omit
`psd_file` for the original uncolored behavior.

```toml
[[components]]
simulator = "glitches"
models = [
  { kind = "blip", rate = 0.1, width = 0.01, psd_file = "ET_D_psd", snr = 12.0, amplitude_distribution = { distribution = "lognormal", mean = 1.0, std = 0.0 } },
]
```

### Sampled SNR distributions

A number for `snr` calibrates every event of a model — or, for a per-class
mapping, every event of a class — to exactly the same loudness. Measured glitch
populations are not like that: they are heavy-tailed, and for the heaviest
classes the tail is where most of the class's effect on a search or a classifier
sits. The `amplitude_distribution` multiplier cannot stand in for it, because a
log-normal has every moment finite while a power law with an index below one has
no finite mean at all.

So `snr` also accepts a **distribution**, and the target is then drawn per event
from the same random stream as the rest of the model — which keeps a run
reproducible for a fixed (version, config, seed) exactly as the fixed-SNR path
is. Two shapes are supported, and both work for `blip`, `scattered_light` and
`deepextractor`:

```toml
# Power law above a threshold, truncated at `maximum` (see below for the
# survival function in each case).
snr = { distribution = "power_law", minimum = 10.0, alpha = 1.34, maximum = 621.2 }

# Draw with replacement from observed SNRs, given inline ...
snr = { distribution = "empirical", samples = [11.4, 42.0, 92.2, 621.2] }
# ... or from a file: one SNR per line, or an HDF5 file with an `snr` dataset
# (the schema `gwmock-noise build-blip-glitch-table` writes).
snr = { distribution = "empirical", file = "observed_snrs.txt" }
```

`alpha` is the exponent of the **survival** function, which is the convention a
Hill or maximum-likelihood tail index is quoted in — one less than the density's
exponent. A tail index measured above some threshold therefore goes in as it was
measured, with `minimum` set to the threshold it was measured above.

The survival function itself depends on whether the tail is capped. With
`maximum` unset it is the plain power law,

```text
S(s) = (s / minimum) ** -alpha,          s >= minimum
```

and setting `maximum` renormalizes that onto `[minimum, maximum]`,

```text
(S(s) - S(maximum)) / (1 - S(maximum)),  minimum <= s <= maximum
```

which reaches zero at the cap instead of carrying probability past it. The
truncated form is what the sampler inverts whenever `maximum` is set, so a
capped configuration is not the uncapped one with its tail discarded — the
probability the cap removes is spread back over the range below it.

Two things are worth being deliberate about:

- **`minimum` is a threshold, not a fit to the whole population.** A measured
  index describes the tail above the threshold and says nothing about the bulk
  below it, so the model reproduces the tail and replaces the bulk with the same
  power law continued down to `minimum`.
- **`maximum` is optional but matters for a heavy tail.** Left unset the power
  law is unbounded, and with `alpha` below 1 a long enough run will eventually
  draw an SNR no detector could produce — at `alpha = 0.4` and `minimum = 10`,
  one draw in a hundred lands above SNR 10⁶. The largest SNR observed for the
  class is the natural cap. Below `alpha` of about 0.052 the cap stops being
  optional: the uncapped draw then runs off the top of the double-precision
  range, so such a configuration is refused when the model is built rather than
  left to fail partway through a run. Every index in the measured range is far
  above that and is unaffected.

For `deepextractor` the two forms compose per class, and can be mixed freely —
one class sampled, another pinned:

```toml
[[components]]
simulator = "glitches"
models = [
  { kind = "deepextractor", rate = { Blip = 3.5e-4, Koi_Fish = 6.2e-4 }, psd_file = "noise_psd.txt", glitch_classes = ["Blip", "Koi_Fish"], amplitude_distribution = { distribution = "lognormal", mean = 1.0, std = 0.0 }, snr = { Blip = { distribution = "power_law", minimum = 10.0, alpha = 1.34, maximum = 621.2 }, Koi_Fish = { distribution = "power_law", minimum = 10.0, alpha = 0.40, maximum = 11841.5 } } }
]
```

Per-event targets are recorded in the glitch truth catalogue, so `target_snr`
reports the value the event was actually drawn with rather than the shape it
came from, and the sampled population can be read back off a finished run.

**What the target means is yours to decide.** Tail indices and SNR tables
usually come from a trigger generator — Omicron, say — whose SNR is defined
against _that pipeline's_ PSD over the band it searched, while this model
calibrates against `psd_file` from `low_frequency_cutoff` upward. Feeding one
into the other equates two SNRs defined against different noise curves over
different bands, which is a statement about the population you are asking for,
not about the sampler: the sampler reproduces whatever distribution it is given
and cannot tell whether that identification is the one you meant. If the two
noise curves differ materially, rescale the measured SNRs before configuring
them, or read the resulting population as "the same loudness distribution,
expressed in this detector's band".

## Gengli blip glitches

`gwmock-noise[gengli]` adds a file-backed `GengliBlipGlitch` model that plugs
into a `glitches` component. The expected population file is an HDF5 file with
an `snr` dataset (no extra needed to read or write one); the built-in CLI can
generate that file from a GravitySpy CSV export:

```bash
gwmock-noise build-blip-glitch-table --gravity-spy-csv gravity_spy.csv --out glitches.h5
```

Programmatic configuration uses the same `NoiseConfig` surface as the built-in
parametric glitches:

```python
from pathlib import Path

from gwmock_noise import (
    GengliBlipGlitch,
    LogNormalAmplitudeDistribution,
    NoiseConfig,
)

config = NoiseConfig(
    detectors=["L1"],
    duration=8.0,
    sampling_frequency=4096.0,
    components=[
        {"simulator": "colored", "psd_file": Path("noise_psd.txt")},
        {
            "simulator": "glitches",
            "models": [
                GengliBlipGlitch.from_population_file(
                    "glitches.h5",
                    rate=0.25,
                    psd_file=Path("noise_psd.txt"),
                    amplitude_distribution=LogNormalAmplitudeDistribution(mean=1.0, std=0.0),
                )
            ],
        },
    ],
)
```

The model samples an SNR from the population table for each injected event,
generates one whitened gengli blip, and colors it against the configured PSD
before additive injection through `InjectGlitches`.

Instead of a population file, the target can come from `snr`, which takes the
same forms as for the PSD-calibrated models: a number, a `power_law` or
`empirical` distribution, or a per-class mapping (gengli generates only `Blip`,
so the mapping names that one class). Configure exactly one of the two:

```python
GengliBlipGlitch(
    rate=0.25,
    psd_file=Path("noise_psd.txt"),
    snr={"distribution": "power_law", "minimum": 10.0, "alpha": 1.34, "maximum": 600.0},
    amplitude_distribution=LogNormalAmplitudeDistribution(mean=1.0, std=0.0),
)
```

Either way the target is the SNR handed to gengli, which imposes it on the
whitened waveform. The colored strain's SNR against `psd_file` scales linearly
with it, by a factor set by each waveform's spectrum and the coloring, rather
than equal to it.

## DeepExtractor glitches

`gwmock-noise[deepextractor]` adds a `DeepExtractorGlitch` model that injects
real O3 glitch reconstructions from the
[DeepExtractor dataset](https://huggingface.co/datasets/tomdooney/deepextractor-glitch-reconstructions)
(CC BY 4.0). The dataset holds 35,000 whitened, amplitude-normalized 2-second
waveforms at 4096 Hz covering seven Gravity Spy classes (`Blip`,
`Fast_Scattering`, `Koi_Fish`, `Low_Frequency_Burst`, `Scattered_Light`,
`Tomte`, `Whistle`); the ~2.3 GB samples file is downloaded lazily on first use
and cached by `huggingface_hub`.

Each injected event draws a reconstruction from the configured classes,
resamples it to the simulation rate, colors it against `psd_file`, and rescales
it so its optimal SNR `sqrt(4 df sum(|h(f)|^2 / S(f)))` against that PSD equals
the configured target. `snr` accepts a single number for all classes, a
per-class mapping, or a sampled distribution per class (see
[Sampled SNR distributions](#sampled-snr-distributions), which is what a
heavy-tailed class needs). `rate` likewise accepts either a single number — the
total Poisson rate shared by all configured classes, drawn uniformly — or a
per-class mapping, in which case each class occurs at its own rate (the total
rate is their sum):

```toml
[[components]]
simulator = "glitches"
models = [
  { kind = "deepextractor", rate = { Blip = 0.04, Koi_Fish = 0.01 }, psd_file = "noise_psd.txt", snr = { Blip = 12.0, Koi_Fish = 8.0 }, glitch_classes = ["Blip", "Koi_Fish"], amplitude_distribution = { distribution = "lognormal", mean = 1.0, std = 0.0 } }
]
```

With the default `amplitude_distribution` mean of 1.0 and std of 0.0 the target
SNR is met exactly; a non-zero std adds multiplicative SNR scatter. Events are
placed by the same Poisson `rate` process as the other glitch models, run
independently per detector: each detector receives its own event times and
waveform draws, and `rate` is the event rate seen by each detector. A `network`
specification instead shares one event process, and one waveform per event,
across the detectors the model applies to, and `rate` is then the rate of that
network process — see [Network-coherent glitches](#network-coherent-glitches).
Note that resampling below 4096 Hz uses linear interpolation without an
anti-aliasing filter, which aliases high-frequency content (the SNR calibration
itself is unaffected).

The dataset is cached by `huggingface_hub` after the first download, so later
runs reuse the cached files. Each run contacts the Hub first to validate the
cached files' ETags and fetch anything missing; if the Hub is unreachable a
warning notes that the ETag check was skipped and the cached files are used
instead, and only a genuinely missing cache raises `LocalEntryNotFoundError`.
Set `local_files_only = true` to skip the network unconditionally and read
straight from the cache.

Set `revision` to pin the download to a specific dataset version — a git branch,
tag, or commit SHA passed straight to `hf_hub_download`. Leave it unset to track
the repository default. Either way the first download resolves to a concrete
commit SHA, and that SHA is what the run metadata records (not the branch name
you asked for). Replaying a run from its metadata therefore fetches the exact
commit that produced it, so glitch generation stays bit-reproducible for a fixed
(version, config, seed) even as the upstream dataset moves.

## Network-coherent glitches

Every glitch model runs an independent Poisson process and an independent random
stream in each interferometer, so two interferometers never carry the same
transient. That is the right default, and it is what the one measurement of the
question says for widely separated sites: over O1 and O2 the LIGO blip
population produced no coincidences inside the ±15 ms window an astrophysical
signal can occupy.

It is not what a network of **co-located** interferometers is expected to do.
Three instruments sharing a site, a vacuum system and a seismic environment see
a common environmental transient in all three at once — and a coincidence veto,
or a null stream, assumes exactly the incoherence such an event breaks. A model
given a `network` specification runs **one** Poisson process for the whole
network, draws **one** waveform per event, and offers it to each interferometer
the model applies to:

```toml
[[components]]
simulator = "glitches"
models = [
  { kind = "scattered_light", rate = 2.7743e-3, duration = 1.75, peak_frequency = 26.0, psd_file = "ET_10_full_cryo_psd", low_frequency_cutoff = 10.0, high_frequency_cutoff = 120.0, amplitude_distribution = { distribution = "lognormal", mean = 1.0, std = 0.0 }, snr = { distribution = "power_law", minimum = 7.5, alpha = 1.4184, maximum = 601.24 }, network = { participation_probability = 1.0, amplitude_ratio_std = 0.0 } },
]
```

`rate` on such a model is the rate of the **network** process, not the rate each
interferometer sees; each of them sees it times `participation_probability`.
`amplitude_ratio_std` gives each participating interferometer a lognormal
multiplier with linear mean 1.0 on the shared waveform, and is zero by default,
which injects the identical strain into all of them.

Two properties are worth knowing because a campaign is likely to depend on them.

**Participation is never conditioned on multiplicity.** "Keep only events that
land in at least two interferometers" is the obvious way to write a coincident
population and the wrong one: it makes what one interferometer's strain contains
depend on which _other_ interferometers the run includes, so the same channel
stops being reproducible between a three-interferometer run and a
two-interferometer one. An event that lands nowhere simply lands nowhere, and
the multiplicity comes out Binomial rather than being imposed.

**What an interferometer receives does not depend on the interferometer list.**
Its events, their waveforms, and whether it took each one are all derived from
the seed, the model, its own name and the event's ordinal. Adding or removing
another interferometer — or adding one part-way through a stream — leaves every
other interferometer's strain bit-for-bit unchanged. Paired-geometry comparisons
rest on this.

Rows of the truth catalogue belonging to one shared event carry the same
`network_event_id`, and each carries the `amplitude_ratio` applied to it; both
are `null` for a model whose interferometers are independent.

## Registered glitch populations

A glitch model says how one class of transient is drawn. A **population** says
which classes a campaign injects, at what rates, into which interferometers,
under one name and one digest — so that every arm of the campaign can be _shown_
to have used the same model rather than asserted to have:

```python
from gwmock_noise import available_glitch_populations, get_glitch_population

available_glitch_populations()  # ['deepextractor-o3-v1', 'et-o3-anchored-v1']

population = get_glitch_population("et-o3-anchored-v1")
population.digest()  # 'sha256:58fb23aef4b4dd0d0038ebdae09da51bdaf638821aca0df97ead74dcbc1dc3b0'
```

`et-o3-anchored-v1` registers two classes for a network of co-located
interferometers, anchored to the measured Advanced LIGO O3 glitch phenomenology:
a short, broadband, single-channel class drawn from the Blip population, and a
longer, low-frequency, network-coherent class drawn from the Scattered Light
population. Its short class is supported to 780 Hz, so it needs a sampling
frequency of at least 1560 Hz; a lower one is refused rather than quietly
narrowed.

`deepextractor-o3-v1` registers the seven DeepExtractor classes (see
[DeepExtractor glitches](#deepextractor-glitches)), each at its measured O3 rate
per interferometer and with its measured O3 SNR tail above 7.5, truncated at its
largest observed SNR. Every interferometer glitches independently. The rates
count every trigger Gravity Spy labelled with the class, at any confidence, over
the pooled H1 and L1 observing time; they total 8.50e-3 Hz, 30.6 per hour. Its
builder takes a run's own settings — `psd_file`, `detectors`,
`low_frequency_cutoff` and `revision` — and a changed setting changes the
digest:

```python
population = get_glitch_population("deepextractor-o3-v1", psd_file="ET_15_full_cryo_psd")
```

`docs/dev/deepextractor_o3_population.md` records how each number was measured
and how well the power laws describe the O3 data.

### In a configuration

A `glitches` component's `models` list accepts a `population` entry in place of
a model. It expands to the population's class models. Its other keys are the
builder's settings, and `digest`, when given, must equal the digest of the
population those settings build, so the configuration fails if the registered
rates, tails or settings have changed:

```toml
[[components]]
simulator = "glitches"
models = [
  { population = "deepextractor-o3-v1", psd_file = "ET_15_full_cryo_psd", digest = "sha256:..." }
]
```

`get_glitch_population(name, **settings).digest()` prints the value to pin. The
pin is also the only record that the models came from a population: after
expansion they are ordinary models. Name the noise curve with a bundled preset
to keep the digest the same on every machine; a file path is part of the digest.
A `population` entry can sit beside ordinary model entries, and takes no `kind`.

Three things a population adds over a bare list of models.

**A digest.** `digest()` is a SHA-256 over the canonical serialization of every
registered quantity _and_ every prose field, so a population that has been
edited — even only in what it claims to mean — cannot present itself as the one
a finished run used. It travels between machines because the noise curve is
named rather than pathed.

**An expected-count decomposition.** `expected_counts()` returns the rate, the
livetime, the detector participation and the selection factor separately,
alongside their product, so a total that comes out wrong is traceable to the
factor that is wrong:

```python
for row in population.expected_counts(livetime_seconds=2048.0, detectors=["E1", "E2", "E3"], snr_threshold=10.0):
    print(row.glitch_class, row.detector, row.rate_hz, row.participation, row.selection, row.expected)
```

**A reusable realization.** `realize()` returns the glitch strain on its own,
with nothing under it, plus its truth catalogue and a stamp carrying the
population name, the digest, the package version and the seed — of which the
**digest** is the value to pin, the package version being
version-control-derived and so different on every commit:

```python
realization = population.realize(
    detectors=["E1", "E2", "E3"],
    duration=2048.0,
    sampling_frequency=4096.0,
    seed=20260919,
)
```

Paired arms of a comparison — a signal arm and a rates-zero arm, two geometries,
two detection thresholds, two ranking statistics — add **that array**, so their
glitch content is bit-identical by construction rather than by two generators
agreeing. The realization does not depend on the base noise, on the other
interferometers in the run, or on whether it was generated in one call or
streamed.

**Read the population's `unanchored` field.** It lists, in the population
itself, every quantity that could not be anchored to a published measurement —
for `et-o3-anchored-v1` that includes the network coherence of its second class,
which is the population's central extrapolation. `docs/dev/glitch_population.md`
is the full record of what each number was measured from, what it was
cross-checked against, and what it is not.

## Schumann-resonance correlated noise

The `schumann` simulator generates strain noise from the global magnetic field
of the Earth–ionosphere cavity. Its Schumann resonances (~7.8, 14, 20, … Hz) are
represented as a sum of Lorentzian peaks (`SchumannParams`:
`mode_frequencies_hz`, `quality_factors`, `amplitudes`), a per-detector
magnetic-to-strain coupling (`coupling_files`) converts the field to strain, and
the shared magnetic origin makes the noise **correlated between detectors**.
That correlated magnetic noise from Schumann resonances is coherent across
globally separated detectors — and can limit stochastic-background searches —
was established observationally by Thrane, Christensen & Schofield, _Correlated
magnetic noise in global networks of gravitational-wave detectors_, Phys. Rev. D
**87**, 123009 (2013) ([arXiv:1303.2613](https://arxiv.org/abs/1303.2613)); see
also Coughlin et al., Class. Quantum Grav. **33**, 224003 (2016) on measurement
and subtraction.

**Why detector positions matter.** Because the resonant field fills the whole
cavity, two detectors see a correlated field whose coherence depends on their
angular separation on the globe, not on their local orientation. The simulator
uses an idealized **isotropic cavity-mode** approximation: the `n`-th resonance
is dominated by spherical-harmonic degree `n` (the cavity modes satisfy
`f_n ≈ (c / 2π R_earth) √(n(n+1))`), whose zonal correlation between two surface
points separated by great-circle angle `θ` is the Legendre polynomial

```text
coherence(f) = P_n(cos θ),   n ≈ round(2π f R_earth / c).
```

The simulator therefore requires each detector's geographic `positions`
(latitude, longitude): nearby sites stay strongly correlated, while widely
separated sites decorrelate (and the coherence changes sign) as `n` grows with
frequency. This `P_n(cos θ)` form is the simulator's own modelling
approximation, not a result taken from the references above.

## Programmatic usage

You can also construct configurations and run the simulator directly from
Python:

```python
from pathlib import Path

from gwmock_noise import DefaultNoiseSimulator, NoiseConfig, OutputConfig

config = NoiseConfig(
    detectors=["H1", "L1"],
    duration=4.0,
    sampling_frequency=4096.0,
    output=OutputConfig(directory=Path("output"), prefix="noise"),
    seed=42,
)

simulator = DefaultNoiseSimulator()
result = simulator.run(config)

for detector, path in result.output_paths.items():
    print(detector, "->", path)
```

Colored-noise components accept `psd_file` values as local paths, HTTP(S) URLs,
and bundled preset names. The Einstein Telescope presets are `ET_D_psd`,
`ET_10_HF_psd`, `ET_10_full_cryo_psd`, `ET_15_HF_psd`, `ET_15_full_cryo_psd`,
`ET_20_HF_psd`, `ET_20_full_cryo_psd`, and the ET2026a curves `ET2026a_10km_psd`
and `ET2026a_15km_psd` (LF and HF combined); the Advanced LIGO presets are
`aLIGO_O3_actual_H1_psd`, `aLIGO_O3_actual_L1_psd`,
`aLIGO_O4_high_projected_psd`, and `aLIGO_O4_low_projected_psd`. The same names
work for `psd_file` on the glitch models, which matters when coloring a
LIGO-derived glitch (DeepExtractor reconstructions and gengli blips are both
LIGO glitches) against the instrument that produced it rather than against an ET
curve.

The `O3_actual` curves are measured O3 spectra and still carry instrumental
lines; the `O4_projected` curves are pre-run sensitivity forecasts, not
measurements. `src/gwmock_noise/data/psd/PROVENANCE.md` records the source
document, the ASD-to-PSD conversion, and a BNS-range cross-check for every
Advanced LIGO curve.

The upstream `gwmock` package is expected to import and compose
`gwmock_noise.NoiseConfig` into its own configuration model and to drive a noise
simulator that implements the `gwmock_noise.BaseNoiseSimulator` interface.

## Frequency resolution and the synthesis window

The colored, correlated, and Schumann simulators synthesize noise in
`window_duration`-second blocks and stitch them together. The frequency
resolution of the generated noise is therefore **approximately**
`Δf ≈ 1 / window_duration` (default `4.0 s` → `0.25 Hz`), largely independent of
`sampling_frequency`. The block length is rounded to a whole number of samples
(`round(window_duration × sampling_frequency)`), so the realized `Δf` can differ
slightly from `1 / window_duration` — most noticeably for short windows or low
sampling rates. Input PSD structure finer than `Δf` cannot be reproduced, so
increase `window_duration` to resolve narrow or fast-varying features:

```python
from gwmock_noise import CorrelatedNoiseSimulator

simulator = CorrelatedNoiseSimulator(
    psd_files={"D1": "d1_psd.txt"},
    detectors=["D1"],
    sampling_frequency=16384.0,
    low_frequency_cutoff=2.0,
    window_duration=16.0,  # Δf = 0.0625 Hz, resolves few-Hz PSD structure
)
```

When the window is too coarse for the input spectrum (or for the requested
`low_frequency_cutoff`), the simulator emits a `WARNING` through the
`gwmock-noise` logger suggesting a larger `window_duration`. A larger window
improves resolution at the cost of more samples per synthesis block.

## Filling the band below the cutoff

The colored simulator generates no noise below `low_frequency_cutoff`, so that
band is almost empty. Real detector noise is loudest there. An empty band
matters when signals or glitches are added to the noise: their faint
low-frequency tails, far below any real noise, are the loudest thing in it. In a
data challenge a participant can low-pass the data and read off the times of
weak events that a search of the analysis band would miss.

`fill_below_cutoff=True` generates noise from 0 Hz up to the cutoff as well,
with the PSD held at its value at the cutoff:

```python
from gwmock_noise import ColoredNoiseSimulator

simulator = ColoredNoiseSimulator(
    psd_file="ET2026a_10km_psd",
    detectors=["E1"],
    sampling_frequency=4096.0,
    low_frequency_cutoff=2.5,
    fill_below_cutoff=True,
)
```

Above the cutoff the noise follows the PSD as before, without the tapers that
otherwise smooth the first hertz above the cutoff and the last hertz below the
Nyquist frequency, where the noise would be thin again. The setting changes the
realization a seed gives, and it is off by default. The PSD must be positive at
the cutoff. A PSD given as `psd_array` has no values between its bins, so the
level is that of its first bin at or above the cutoff, or of its last bin when
there is none; such a PSD is never tapered. A band left empty above
`high_frequency_cutoff` is not filled, and the taper of a tabulated PSD below
that cutoff stays: for data that hides injections leave that cutoff out, and use
a PSD that reaches the Nyquist frequency. The correlated and Schumann simulators
do not take the setting.

## Choosing the window from a covariance tolerance

The colored simulator crossfades independently drawn windows, so the covariance
of its output departs from that of the target spectrum. Part of the departure is
stationary: the spectrum is smoothed on the scale of the window. The other part
is cyclic: the periodic crossfade correlates frequencies that the target leaves
independent. Both shrink as the window grows. The **total covariance error**
measures them together, relative to the target, over an analysis band. It was
evaluated for this simulator in

> I. C. F. Wong, _Choosing a generator for streaming Gaussian noise in
> gravitational-wave mock data: accuracy, cost and reproducibility_,
> [arXiv:2611.01624](https://arxiv.org/abs/2611.01624); data release
> [doi:10.5281/zenodo.23243286](https://doi.org/10.5281/zenodo.23243286).

Instead of a window, you can pass the largest error you accept. The simulator
takes the shortest evaluated window whose error meets it:

```python
from gwmock_noise import ColoredNoiseSimulator

simulator = ColoredNoiseSimulator(
    psd_file="aLIGO_O4_high_projected_psd",
    detectors=["H1"],
    sampling_frequency=4096.0,
    covariance_tolerance=1e-3,
)
simulator.window_duration  # 64.0
simulator.metadata["colored_noise"]["covariance_tolerance"]
# {'requested': 0.001, 'preset': 'aLIGO_O4_high_projected_psd',
#  'evaluated_error': 0.000996..., 'error_band_hz': [10.0, 2044.0],
#  'source': 'doi:10.5281/zenodo.23243286'}
```

In a configuration file the option goes on the component:

```toml
[[components]]
simulator = "colored"
psd_file = "aLIGO_O4_high_projected_psd"
covariance_tolerance = 1e-3
```

The simulator never evaluates the error itself, because an evaluation takes
minutes to hours. It reads the evaluated errors bundled with the package. The
window it returns is always one that was evaluated: between two evaluated
windows it takes the longer one, never an interpolated one.

### What the evaluated errors hold for

An evaluated error describes one configuration. With `covariance_tolerance`, the
simulator adopts that configuration:

- **Target.** The target is held flat below 5 Hz at its value there. The aLIGO
  curves start at about 10 Hz, so between 5 Hz and their first point they are
  continued by the power law of their lowest octave. The ET curves start at 1
  Hz, so their tabulated 1–5 Hz wall is **replaced** by the flat value at 5 Hz,
  up to 14 orders of magnitude lower: the generated noise has no seismic wall
  below 5 Hz. The noise is generated from 0 Hz to the Nyquist frequency, so no
  taper or cut falls inside the analysis band. The metadata records the curve's
  first tabulated frequency and the continuation settings.
- **Band.** The error is measured from 10 Hz on the aLIGO curves, and from 5 Hz
  on the ET curves. It runs to 2048 Hz, or to 4 Hz below the Nyquist frequency
  if that is lower.
- **Curve.** The bundled curve must be passed by name, or as the path of the
  bundled file itself, and must be unmodified. Each entry carries the SHA-256 of
  the curve it was evaluated for.
- **Edge.** The errors are for this continued target, the paper's specified
  edge. The data release also evaluates a hard edge, a target that is zero
  outside the analysis band, as the cutoffs give when they are set at the band
  edges. `covariance_tolerance` does not cover it: there the generators also
  taper the spectrum over 1 Hz inside the band, and that taper, which a longer
  window does not remove, dominates the error, so a tolerance would not select a
  useful window.
- **Source.** Each error records where it comes from: the data release, or an
  evaluation merged into the table (see
  [Adding evaluated errors to the bundled table](#adding-evaluated-errors-to-the-bundled-table)).
  The metadata's `source` cites it.

For the same reason, a tolerance cannot be combined with `window_duration`,
`low_frequency_cutoff`, `high_frequency_cutoff`, `psd_schedule` or `psd_array`.
A simulator built from a tolerance also refuses to generate at a sampling
frequency other than the one it was built for.

### Supported curves

The evaluated windows at 4096 Hz, with their total covariance errors:

| Curve (`psd_file`)            | 8 s    | 16 s   | 64 s   | 256 s  | 1024 s   |
| ----------------------------- | ------ | ------ | ------ | ------ | -------- |
| `aLIGO_O4_high_projected_psd` | 5.4e-2 | 1.3e-2 | 1.0e-3 | 1.6e-4 | 1.2e-4\* |
| `aLIGO_O3_actual_H1_psd`      | 1.9e-2 | 6.5e-3 | 8.0e-4 | 1.0e-4 | 1.2e-5\* |
| `ET_D_psd`                    | 1.8e-2 | 5.7e-3 | 6.0e-4 | 7.9e-5 | 1.1e-5   |
| `ET_10_full_cryo_psd`         | 2.6e-2 | 1.1e-2 | 1.8e-3 | 2.1e-4 | 3.3e-5   |

An asterisk marks an evaluation whose cyclic part did not converge. Such a value
leaves out part of the error, so it is not an upper bound, and the simulator
refuses any tolerance that only an unconverged evaluation meets. The same holds
for every longer window (2048 s and 4096 s, not shown).

At 8192 Hz the only converged window is 8 s, evaluated with gwmock-noise 0.19.0
and merged into the table, with errors close to those at 4096 Hz: 5.4e-2,
1.9e-2, 1.8e-2 and 2.6e-2 for the four curves above, in that order. A tolerance
at 8192 Hz therefore selects 8 s, or is refused if it is tighter. Longer windows
at 8192 Hz do not converge within the method's harmonic limit.

### When a tolerance is refused

`UnsupportedCovarianceToleranceError`, a subclass of `ValueError`, is raised
when the bundled errors do not cover a request:

- the PSD is not one of the curves above, or not the bundled file;
- the sampling frequency was not evaluated;
- no evaluated window meets the tolerance;
- the shortest window that meets it was not converged.

The message says which case applies. For a curve or a sampling frequency the
table does not cover, evaluate the error yourself, as below, and generate with
the target and settings the evaluation records.

### Evaluating the error for another PSD

`gwmock-noise evaluate-covariance-error` computes the total covariance error of
the crossfade for a PSD table, by the method and code that produced the bundled
errors. It continues the curve as `covariance_tolerance` does (flat below 5 Hz,
power law between 5 Hz and a first point above it) and runs the simulator from 0
Hz to the Nyquist frequency, so its results are comparable with the table above:

```bash
gwmock-noise evaluate-covariance-error my_psd.txt \
    --sampling-frequency 4096 --analysis-band 10 2048 \
    --window-duration 8 --window-duration 16 --window-duration 64 \
    --out my_psd_errors.json
```

For each window it prints the error and whether its cyclic part converged. Treat
an unconverged value as you would an asterisk above: it is not an upper bound.

An error describes the continued target run from 0 Hz, not your table run with
the simulator's defaults, which start at 2 Hz and do not continue it. The
command therefore writes the target it evaluated next to the result
(`my_psd_errors_target.txt` above), and records for each window the
`ColoredNoiseSimulator` settings that generate the noise the error describes:

```python
simulator = ColoredNoiseSimulator(
    psd_file="my_psd_errors_target.txt",
    sampling_frequency=4096.0,
    low_frequency_cutoff=0.0,
    high_frequency_cutoff=2048.0,
    window_duration=16.0,
)
```

The PSD table must be finite and non-negative, extend beyond 5 Hz, be positive
with two or more points in the range the power law is fitted over when it starts
above 5 Hz, and must cover the analysis band, which must start at 1 Hz or above,
clear of the simulator's taper above 0 Hz, hold at least two frequency bins, and
not be all zero; anything else is refused, since the error would measure the
table's end, the taper, or a target that is not a number, or would not be
defined. The PSD's overall scale does not matter, since the error is relative to
it, but a table whose band lies more than about 160 orders of magnitude below
its peak cannot be evaluated in double precision, as the error's square
overflows or the band's norm underflows, and is refused. A table that stops
below the Nyquist frequency is generated as zero beyond its last point, as its
target is. The error is measured over the analysis band, cut 4 Hz below the
Nyquist frequency; the error over the band up to the Nyquist frequency, which
includes the simulator's roll-off there, is recorded beside it. The JSON result
also records the gwmock-noise version, the settings and the SHA-256 of the PSD
file, and is rewritten after each window, so an interrupted run keeps the
windows it finished.

The error is computed exactly, from the algebra of the crossfade, not from
realizations, but the cost grows quickly with the window. At 4096 Hz on the
bundled curves, a 16 s window took 10 s to about a minute, a 64 s window 2 to 9
minutes, and a 256 s window takes hours; windows of 1024 s and more need several
gigabytes of memory, and can be reported unconverged after 16 or 32 harmonics,
when the pairs of components that straddle 0 Hz and the Nyquist frequency lie
beyond the harmonic cap: for the bundled curves, every window of 2048 s and
more, and 1024 s on the aLIGO curves. Start with short windows and stop at the
first one that meets your tolerance. The same evaluation is available in Python
as `gwmock_noise.diagnostics.crossfade_covariance_error`, with the target and
the settings from `crossfade_target` and `simulator_settings` in the same
module.

### Adding evaluated errors to the bundled table

For a curve the table already covers, a result of `evaluate-covariance-error`
can extend it: windows the table lacks, a sampling frequency it lacks, or a
window whose evaluation did not converge, replaced by one that did. Evaluate
with a release of gwmock-noise that includes the command (one after 0.18.4), not
a development build, over the curve's band (10 to 2048 Hz for the aLIGO curves,
5 to 2048 Hz for the ET curves), and merge the result from a clone of the
repository:

```bash
gwmock-noise evaluate-covariance-error ET_D_psd \
    --sampling-frequency 8192 --analysis-band 5 2048 \
    --window-duration 8 --window-duration 16 \
    --out ET_D_8192.json
uv run python scripts/build_covariance_tolerance_table.py --merge ET_D_8192.json
```

The script downloads the data release (or takes it from `--archive`), rebuilds
the table from it and the evaluations already merged, and refuses a result that
describes another configuration: another curve or a changed one, another target,
other method constants, another band, or a version that is not a plain release
number (the check reads the version the result records; it cannot tell a release
from a build that reports one). It also refuses a result that adds nothing: no
window the table lacks, and no converged error where the table's is not. A
converged error in the table is never replaced by an unconverged one, and all
converged errors of one window, from the release and every evaluation, must
agree to a relative 1e-10: a result that disagrees is refused. Where several
sources give a window, the table keeps a converged error before an unconverged
one, the release before an evaluation, and otherwise the evaluation whose id
sorts first, so the table does not depend on the order of merging. The result is
copied, byte for byte, to
`src/gwmock_noise/data/covariance_tolerance/evaluations/`, and the table lists
it with its SHA-256, even once other results cover all its windows, so
`--check`, which rebuilds the table from the release and those files, notices a
change to any of them. The target file written beside the result is not copied:
the result records its SHA-256, and the target can be regenerated from the
bundled curve with `crossfade_target`. Open a pull request with both. A curve
the table does not cover needs a bundled PSD first, and is not added by a merge;
open an issue to propose one.

## Spectral covariance utilities

`gwmock_noise.spectral` exposes the lower-level PSD/CSD operations used by the
correlated-noise simulator. These helpers are signal-agnostic, so
`gwmock-signal` can use them when building multi-detector SGWB data products
without depending on simulator internals.

The convention is one-sided spectra in units of strain squared per Hz. For each
positive real-FFT bin with spacing `df`, a spectral covariance matrix `S(f)` is
converted to complex coefficient covariance `S(f) / (2 df)`. The inverse real
FFT then applies the simulator normalization `df * n`, where `n` is the chunk
length. With this convention, a one-sided periodogram of long generated strain
segments recovers the input PSD/CSD away from taper and edge effects.

The public workflow is:

1. Load and interpolate detector PSDs with `load_and_interpolate_psd(...)`.
2. Load and interpolate pairwise complex CSDs with
   `load_and_interpolate_csd(...)`.
3. Assemble per-frequency Hermitian matrices with
   `assemble_hermitian_spectral_matrices(...)`.
4. Build regularized coefficient-space Cholesky factors with
   `cholesky_factors_from_spectral_matrices(...)`, or use
   `build_spectral_covariance_from_files(...)` to perform the whole file-backed
   path.
5. Draw real detector chunks with `simulate_spectral_covariance_chunk(...)`.

When `output.format = "gwf"`, `run(config)` reuses the built-in GWpy/GWF output
stack to write frame files instead of NumPy artifacts. The metadata sidecar is
still written, and `SimulationResult.output_paths` points to the generated GWF
files.

For stateful continuation across chunk boundaries, use the public streaming
contract instead of reseeding separate runs:

```python
import numpy as np

from gwmock_noise import ColoredNoiseSimulator, open_stream

simulator = ColoredNoiseSimulator(
    psd_file="example_psd.txt",
    detectors=["H1", "L1"],
    sampling_frequency=4096.0,
)
stream = open_stream(
    simulator,
    chunk_duration=4.0,
    sampling_frequency=4096.0,
    detectors=["H1", "L1"],
    seed=42,
)

first_three_chunks = [next(stream) for _ in range(3)]
strain_h1 = np.concatenate([chunk["H1"] for chunk in first_three_chunks])
```

`open_stream(...)` is the supported public continuation surface for
`NoiseSimulator` implementations. The shipped colored, correlated and Schumann
simulators keep their overlap-add state inside the iterator, so concatenating
sequential chunks of any length reproduces the same realization as one seeded
single-shot `generate(...)` call.

<!-- prettier-ignore-start -->
!!! note "Seeded multi-detector white noise changed after v0.15.0"
    `WhiteNoiseSimulator` and `DefaultNoiseSimulator` now draw white noise
    time-major from their shared generator — every detector's sample `k` before
    any detector's sample `k + 1` — so a seeded stream continues one realization
    for any number of detectors. Releases up to v0.15.0 drew each detector's
    full array in turn, which kept that property for one detector only. For a
    fixed seed, single-detector output is unchanged, but output for two or more
    detectors differs from v0.15.0 and earlier releases.
<!-- prettier-ignore-end -->

## Overlap-save FIR colouring

`OverlapSaveFirSimulator` is a bounded-state alternative to the overlap-add
simulators. It designs a single causal colouring filter from the target PSD and
applies it to white noise with **overlap-save block convolution**, so the only
continuation state is the filter memory: a running stream holds
`filter_length - 1` input samples per detector no matter how long it runs.

The filter is the inverse transform of the target's square root, truncated to
`filter_length` samples around zero lag and tapered with a Hann design window.
With `minimum_phase=True` (the default) a cepstral minimum-phase factorisation
concentrates the filter energy at the front, so the truncation loses less of the
target.

`filter_length` (`L_f`) is the accuracy/state trade-off knob. It must be a power
of two between `2**4` and `2**16` samples: a longer filter follows the target
spectrum more closely and costs more state.

```python
from gwmock_noise import OverlapSaveFirSimulator

simulator = OverlapSaveFirSimulator(
    psd_file="example_psd.txt",
    filter_length=512,
    detectors=["H1"],
    sampling_frequency=4096.0,
)
strain = simulator.generate(4.0, 4096.0, ["H1"], seed=42)
print(simulator.state_nbytes, simulator.resume_metadata_nbytes)
```

The simulator also accepts an in-memory one-sided target as `target_psd` (with
an optional `target_frequencies` grid) instead of a file, so an analytic target
can bypass the tabulated-curve interpolation.

## AR (Levinson-Durbin) and ARMA / state-space simulators

`ARNoiseSimulator` fits an all-pole model to the autocovariance implied by the
tabulated PSD with the **Levinson-Durbin recursion**. Stability is guaranteed by
construction: for a positive-definite autocovariance every reflection
coefficient has magnitude below one, so every pole lies strictly inside the unit
circle. The recursion enforces the pre-registered limits while it runs and
raises `FitError` if a coefficient reaches the unit circle or the prediction
error loses its sign, so a fit that cannot be trusted fails instead of
degrading. The metadata records the conditioning diagnostics
(`max_reflection_coefficient`, `min_prediction_error`,
`toeplitz_condition_number`), the state size in bytes, and the relative PSD
residual per geometric band (`fit_residual`).

```python
from gwmock_noise import ARNoiseSimulator

simulator = ARNoiseSimulator(
    psd_file="aLIGO_O4_high_projected_psd",
    order=256,
    detectors=["H1"],
    sampling_frequency=4096.0,
    low_frequency_cutoff=20.0,
)
strain = simulator.generate(4.0, 4096.0, ["H1"], seed=42)
print(simulator.metadata["autoregressive_noise"]["conditioning"])
print(simulator.metadata["autoregressive_noise"]["fit_residual"])
```

`ARMANoiseSimulator` adds a moving-average numerator on top, giving a
bounded-state ARMA / state-space filter. Spectral lines are handled by **pole
placement**: each requested (or detected) line contributes a conjugate pole pair
whose radius is set by the line width. The target is pre-whitened by those
poles, the smooth remainder is fitted with the same stable Levinson recursion,
and the numerator is obtained by **log-spectrum matching** (fitting the log
spectrum with a cosine series and factoring it with the cepstral method). The
metadata reports both orders, the state size, the placed lines and the per-band
residual.

```python
from gwmock_noise import ARMANoiseSimulator

simulator = ARMANoiseSimulator(
    psd_file="ET_D_psd",
    ar_order=192,
    ma_order=32,
    detectors=["H1"],
    sampling_frequency=4096.0,
    low_frequency_cutoff=5.0,
    detect_lines=True,
)
strain = simulator.generate(4.0, 4096.0, ["H1"], seed=42)
print(simulator.metadata["autoregressive_moving_average"]["placed_lines"])
```

`ARMANoiseSimulator` also accepts an in-memory `target_psd` (with an optional
`target_frequencies` grid) instead of a file. Both simulators expose
`state_nbytes` and support `export_state()` / `import_state()` exactly like the
other bounded-state simulators; the reported `state_size` is the delay-line
length the filter actually carries, including the two taps each placed conjugate
pole pair adds.

### Line detection and placed-pole widths

`detect_lines` is off by default, and when it is on, two defaults govern it:
`line_prominence` (the minimum ratio of a local maximum to the median of the
fitted band, 15.0) and the width given to a line whose width you do not supply
(0.46 Hz). Neither is a round number picked for convenience -- both are measured
over the lines the bundled presets tabulate, and
[Anchored Quantities](../dev/anchored_quantities.md) records the measurement,
including the per-band fit tolerances and what the ET-D lowest-band residual is
a floor of.

Two properties of pole placement are worth knowing before you turn it on. The
prominence is a ratio to the median of the _whole_ fitted band, not a local
prominence, so its measured accuracy does not carry over to a band much narrower
than the full one up to Nyquist. And a placed pole's peak height follows from
its width alone, not from how far the target's line rises above its
surroundings, so on a tabulated curve whose lines are one to three samples wide
the model overshoots at the line: placing the eight lines detected on the
measured O3 Hanford curve raises the worst per-band residual from 0.36 to about
`1e14`. Place poles for lines whose width you know and whose contrast is modest,
pass `line_widths` explicitly when you do, and read the reported `fit_residual`
rather than assuming the lines were reproduced.

## Multichannel generation from a PSD/CSD matrix

`MultichannelNoiseSimulator` generates correlated multichannel noise from a
tabulated PSD/CSD matrix. It fits a causal minimum-phase matrix spectral factor
with the **Whittle block Levinson-Durbin recursion** -- the multivariate form of
the AR recursion above -- and drives the resulting vector autoregression

```text
x_t = -A_1 x_{t-1} - ... - A_p x_{t-p} + V^{1/2} w_t
```

with white innovations. Stability is guaranteed by construction: the recursion
keeps the prediction-error covariance positive definite, so every zero of
`det A(z)` lies strictly inside the unit circle and the filter and its inverse
are both causal. The continuation state is the `order` samples of history per
channel, independent of the generated span.

The cross-spectral matrix may be given as files (`psd_files` plus `csd_files`,
in the same form as `CorrelatedNoiseSimulator`) or directly as an array
(`target_matrices` with `target_frequencies`). A pair without a CSD file means
zero coherence. A complex CSD's phase is carried into the cross-channel lag
covariances; the stored value is the one-sided cross-spectrum whose
autocovariance is its inverse transform, so a CSD exported by a tool that
defines the opposite conjugation should be stored conjugated. The metadata
records the fit method, the order, the per-band relative Frobenius residual of
the modelled cross-spectral matrix against the target, the conditioning
diagnostics and the state size. An in-band target that is not positive definite
raises `FitError` rather than being silently changed, unless a relative ridge is
requested through `regularization_epsilon`, which is applied as a zero-lag
(white) floor.

```python
from gwmock_noise import MultichannelNoiseSimulator

simulator = MultichannelNoiseSimulator(
    psd_files={"E1": "E1_psd.txt", "E2": "E2_psd.txt"},
    csd_files={("E1", "E2"): "E1_E2_csd.txt"},
    order=256,
    detectors=["E1", "E2"],
    sampling_frequency=4096.0,
    low_frequency_cutoff=5.0,
)
strain = simulator.generate(4.0, 4096.0, ["E1", "E2"], seed=42)
print(simulator.metadata["multichannel_noise"]["fit_residual"])
```

**Relationship to `CorrelatedARNoiseSimulator`.** The incumbent multichannel
generator takes the per-frequency Cholesky factor of the same target and
truncates it to a VMA, so its filter is causal only through truncation; the
Whittle factor is causal by construction, and its state is a bounded recursion
history of the same order. The two are compared on a shared target in the test
suite, where the Whittle generator's band-integrated PSD and CSD errors are
smaller at equal order.

The comparison against an independent exact multivariate circulant embedding
(Helgason, Pipiras and Abry 2011) is not part of this branch: the paper-side
reference does not exist yet and that arm is recorded as gated and unanchored.
The generator is therefore verified against the target's own PSD/CSD definition
and the analytic per-band comparisons, not against an independent exact
multivariate reference.

## Resuming a stopped stream

The colored and overlap-save FIR simulators can persist the small state a
stopped stream needs to resume, without writing generated strain to disk.
`export_state()` returns a picklable snapshot of the bit-generator state and the
chunk counter (plus the filter memory for the FIR simulator), and
`import_state(snapshot)` on an identically configured simulator restores it by
regenerating the previous window, and any samples left over from the last step,
from the bit-generator state:

```python
snapshot = simulator.export_state()
# Write snapshot with pickle or JSON, then stop the process.
resumed = ColoredNoiseSimulator(
    psd_file="example_psd.txt",
    detectors=["H1", "L1"],
    sampling_frequency=4096.0,
)
resumed.import_state(snapshot)
next_chunk = resumed.generate(4.0, 4096.0, ["H1"])
```

A stream stopped after any chunk and resumed this way is bit-identical to an
uninterrupted run; the resume boundary is not restricted to the first chunk.

## See also

- **`ParallelAdapter`** (`gwmock_noise.parallel`) — parallelize
  independent-detector simulators; read the API docs for backend limitations on
  correlated simulators.
- **`open_stream` / `take`** — public helpers for opening and collecting
  stateful chunk streams; see `gwmock_noise.simulators` in the
  [API reference](../api/index.md).
- **[Custom simulators](custom_simulators.md)** — implement the `NoiseSimulator`
  protocol so `open_stream(...)` can consume your simulator without
  package-internal hooks.
- **Diagnostics** (`gwmock_noise.diagnostics`) — PSD estimation and simple
  statistical checks for validating realizations.

# HumanDynamics

- `theories/`: manuscript "Tests of theories of human dynamics beyond heavy-tailed distributions", code and results. See `theories/README.md`.
- `theories/physics/`: queue of trapped atoms (Sec. III and App. C of the manuscript).
  - `exact.py` exact waiting times and occupations; `asym.py` p->1 formula; `check.py`, `probe.py` checks
  - `mc.c` simulation (`cc -O2 -o mc mc.c`), needed by `figures.py` and `check.py`
  - `realizations/quantum/`: `q3d.py` 3D Schrodinger equation for the release (runs in `jobs.txt`, `jobs2.txt`, plus
    `Rb87 3 100 4`), `noise1d.py`, `noise2.py` laser noise, `virtual.py` simulated experiment (run before `figures.py`)
  - Not used in the manuscript: `realizations/` semiclassical estimates and imperfect-queue simulations, few fermions in one
    trap (`single_trap.py`, `quantum/fermions.py`), quantum dot (`dot.py`, `quantum/dotq.py`).

`theories/physics/event_time/`: independent escape in event time and simulated experiment. `event.c` (`cc -O2 -o event event.c -lm`) and `run.sh`: independent escape in event time; `expt2.py`, `final.py`: simulated experiment with images between ramps; `stream.py`: the version in the manuscript, loaded by a dilute stream of atoms; `flux.py`: the same with an ideal release; `loss.py`, `final_loss.py`: earlier version with placed atoms and background-gas loss; `an.py`, `kl.py`: analysis. `figures.py` reads `expt_stream.npy` and `ev_*.txt` from here.

## License

The code and results are under the MIT license (`LICENSE`). The manuscript and its figures are not covered by it.

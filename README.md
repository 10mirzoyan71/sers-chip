# Which gold pattern really helps a Raman spectrum?

A simulation study of cheap surface-enhanced Raman (SERS) chips: resist lines printed on glass and covered with a thin
gold film, read with a 785 nm laser. The question is practical: **how fine must the printed lines be before the chip is
worth making, and does it change the ratios between Raman bands?**

![Gain of the best chips](results/gain.png)

## Result so far (simulation only, the chip has not been made or measured yet)

Gain = Raman signal on the chip / signal on flat gold, geometric mean of the 1003, 1448 and 1602 cm⁻¹ bands,
unpolarised light, light cone NA 0.2, 60 nm of gold.

| Chip | Line / gap / depth (nm) | Thin film (5–100 nm above the chip) | Cell-like layer (3 µm) |
|---|---|---|---|
| Flat gold + 80 nm clear layer, no pattern | – | ×5.8 | ×1.0 |
| Lines and gaps ≥ 1000 nm | 1163 / 2000 / 108 (film), 1172 / 1000 / 131 (cell) | ×6.7 | ×1.2 |
| Lines and gaps ≥ 500 nm | 575 / 1018 / 89 (film), 1286 / 676 / 176 (cell) | ×9.0 | ×1.25 |
| Lines and gaps ≥ 250 nm | 312 / 455 / 93 (film), 260 / 418 / 158 (cell) | ×31 | ×1.9 |

* **A coarse pattern is hardly worth printing.** With 1 µm features it is about as good as a plain clear layer on gold.
* **Thick samples gain little.** The enhanced field ends within a few hundred nm, a yeast cell is several µm thick.
* **Even gain is cheap.** Asking for equal gain in the three bands (within 15 %) costs little or nothing.
* **50 nm of gold is almost enough, 30 nm is not** (×27 and ×12 instead of ×31 for the finest film chip).
* **The light cone matters most:** the ×31 chip gives about ×41 at NA 0.1 and ×22 at NA 0.3.
* Printing errors of ±30 nm in line width, ±15 nm in depth or ±2 % in period leave at least ×25.

## What must the printer be able to do, and what would a DVD give?

![Smallest line and DVD](results/fine_lines.png)

* **350 nm is fine enough, 500 nm is not.** Best straight-line chip when lines and gaps must be at least 300 / 350 / 400 / 500 nm:
  ×30 / ×27 / ×19 / ×11. Finer than 300 nm brings nothing more: the best chips found that really use lines or gaps of 200–250 nm give
  ×24, of 50–100 nm ×8. (Equal gain in the three bands is not required here, unlike in the table above.)
* **A gold-coated DVD is a cheap first chip.** Its grooves have a period of about 740 nm. With 50 nm of gold and grooves of 90–110 nm, as
  [measured on the metal layer of DVD-R discs](https://doi.org/10.1039/c8ra03191f) (86–106 nm), the calculated gain is ×5–25, depending on
  the groove width; with 29 nm, as on [one DVD-RW](https://doi.org/10.1051/bioconf/202622601006), ×3–10. The plastic under the dye can be
  deeper (×4–17 at 150 nm), and real grooves are rounder than the rectangles used here, so the disc has to be measured first.
* **`layout/chip.gds` is ready for a lithography writer:** 20 numbered fields of 0.5 mm with one common height of 93 nm (line width and
  period varied around the best chip, four zigzags, lines turned by 90°, coarser lines, flat gold as the reference). `layout/chip.png`
  shows them, `layout/fields.csv` lists sizes and calculated gains.

Too few light directions mislead such a search: with 7 of them one chip looked like ×40 and really gives ×27. The search uses 21.

## Is the simulator right? Two tests against published measurements

![Simulator against measurements](results/experiment.png)

Both test chips were made and measured by other groups. The sizes come from their papers, nothing was adjusted, and the
calculations were finished before the measured points were read off the figures.

**Gold lines on a gold film, tilted under the laser** (100 nm wide, 30 nm high, periods 300, 400, 500 nm; lasers 633, 660, 785 nm;
[Gillibert et al. 2016](https://doi.org/10.1088/0957-4484/27/11/115202), [authors' version](https://hal.science/hal-01534295)):

* **The resonances are where they should be.** 49 measured peak positions between 510 and 905 nm: the typical difference is
  6 nm, 47 of the 49 are within 20 nm.
* **The Raman signal follows the right trend.** Correlation with the tilt +0.77 to +0.85 in eight of nine curves, +0.48 in the
  ninth (633 nm, period 500 nm). One scale factor per laser was needed because the counts are in arbitrary units.
* **The simulated contrast is too high.** At 785 nm the measured signal changes 2.4–3.6 times with the tilt, the simulated one
  8–15 times. The authors saw the same in their own calculation and blame rough gold and the light cone; the cone is
  included here, so it is not the main reason.

**Gold-coated polymer lines, 532 nm laser** ([Chang et al. 2020](https://doi.org/10.3390/nano10040776)), the construction closest to ours:

* **The size of the gain is missed.** Measured ×5–14 for periods of 200–800 nm, calculated ×1.0–1.7 (dye in water) or ×1.4–4.1
  (dye in air). The paper does not say which medium covered the dye.
* Light across the lines helps more than light along them, in the calculation and in the measurement.
* An idea tried after seeing the measurement, molecules on the side walls too, explains a part: with the dye in air the
  calculated gain is then 1.0–3.9 times too low instead of 1.3–9.6 times, but it still peaks at the wrong period.
* The paper's own field calculation is not reproduced either. The reason is open: rough sputtered gold, the real shape of the
  lines, or gold at 532 nm, where it absorbs strongly.

**What this means for the table above:** the simulator puts the resonances of real gold lines in the right place, but neither the
size of the gain nor the order of the best chips is confirmed. ×31 is the result for perfectly smooth and regular gold; only a
measurement next to flat gold will show the real gain.

## Does a zigzag help?

![Zigzag against straight lines](results/zigzag.png)

The finest film chip (312 / 455 / 93 nm), bent into zigzags, full light cone:

* **Not clearly stronger.** Unpolarised light gives ×30 for straight lines, ×29 for zigzags of 15° and 30° (1500 nm long) and ×33 at
  45° with a 3000 nm zigzag, which is too close to ×30 to call it better.
* **Short 45° zigzags lose.** ×17 when the zigzag is 1500 nm long, ×10 at 800 nm.
* **Less sensitive to how the chip is turned.** With a polarised laser straight lines give ×52 or ×9 depending on the
  orientation, a 30° zigzag ×39 or ×19, the long 45° zigzag ×33 or ×34. That is its real advantage.
* Long segments behave like straight lines turned by the angle (×31 at 45°). In that limit the coarse chip (1163 / 2000 / 108 nm)
  gives about ×7 with or without a zigzag; its corners were not computed.

Checked for one light direction with more orders, these numbers move by up to about 8 %. A long zigzag needs about 10 orders
along the lines: with only 3, the 3000 nm zigzag came out as ×20 instead of ×33.

## Can a neural network replace the simulator?

![Accuracy of the network and its search](results/learning.png)

Eight small deep networks (4 layers of 256, trained together on a laptop GPU in about 10 s) learn the gain from the line, the
gap and the depth. 1280 evenly spread chips were simulated, the last 256 were never used for training.

* **Typical error 6.3 % on unseen chips**; 90 % of them are within 23 %.
* **A Gaussian process is just as good (6.2 %).** Nearest neighbours reach 10.4 %, random trees 11.0 %. With three numbers per
  chip there is no advantage in depth.
* **It is fast:** one million chips in about 1.4 s.
* **As a guide it saves simulations:** starting from 256 chips it needed 128 more to find 282 / 474 / 110 nm with an
  accurately computed ×29.5. All 1280 evenly spread chips contain nothing better than ×22.6 (training settings). The
  search with random mutations found ×31 after 876 simulations.
* **The Gaussian process is the steadier guide.** From three different starts with different candidates and 128 more simulations
  each, it reached ×30.9, ×29.0 and ×31.0, the network ×28.8, ×23.2 and ×31.0 (training settings, lines and gaps ≥ 250 nm).
  Three starts are few, but nothing here speaks for the more complicated network.

## Can a network learn the field from Maxwell's equations alone?

`pinn.py` trains a physics-informed network (PINN) for one chip (312 / 455 / 93 nm), one wavelength and straight light, without
any simulated example, and compares the field 5–100 nm above the chip with the solver:

| Light | Difference from the solver | Training | Solver |
|---|---|---|---|
| Flat gold, both polarisations | below 0.01 % | about 10 s | – |
| Electric field along the lines (TE) | 0.04 % | 88 s | 0.07 s |
| Electric field across the lines (TM) | 2.0 % | 436 s | 0.04 s |

* TM is the hard and the useful case: the field is infinite at sharp gold corners. A plain network stayed at about 40 %. It
  needed the known field shape at the corners as an input, less weight there and a separate thin sheet of air above the chip.
* The solver itself changes by 0.1 % in TM when its orders go from 60 to 90, so the 2 % belongs to the PINN. It was reached
  after 60 of 300 steps and more training did not lower it. The mean intensity is right to 0.02 %, the errors are local.
* One gain value needs 64 such fields, so for this problem a PINN is a check of the physics, not a faster tool.

## How it works

* `serschip/rcwa.py` – rigorous coupled-wave solver for line gratings, both polarisations.
* `serschip/gpu.py` – the same solver for the graphics card, without eigenvalues: thin slices are doubled until they are as thick as
  the layer. It agrees with `rcwa.py` to 1e-10 and was 3–6 times faster than one CPU core. The zigzag solver uses it too
  (same fields to 3e-10).
* `serschip/chip.py` – chip geometry, samples, Raman gain. The signal at a point is the laser intensity there times the
  intensity a wave at the *Stokes* wavelength would make there (reciprocity), averaged over the sample and the light cone.
* `search.py` – random search and refinement, then an accurate recalculation of the finalists.
* `verify.py` – printing errors, gold thickness and loss, light cone, numerical convergence.
* `serschip/zigzag.py` – zigzag lines, solved in sheared coordinates in which the lines are straight; any light direction.
* `serschip/guard.py` – waits from 75 °C and stops the calculation when the CPU reaches 90 °C or the battery falls to 25 % (CPU
  sensor: ASUS only). A thread looks four times a second, also in the middle of a long step.
* `zigzag_study.py` – zigzags against straight lines.
* `dataset.py` – training data; `surrogate.py` – the deep network, its rivals and the search it guides.
* `pinn.py` – the physics-informed network for one chip.
* `experiment_tilt.py`, `experiment.py` – the two tests against published measurements; `measured/` – points read off the figures.
* `fine_lines.py` – the best chip for every smallest line; `dvd.py` – gold-coated DVDs; `layout.py` – the pattern file (GDSII).
* `figure_make.py`, `figure.py`, `figure_zigzag.py`, `figure_learning.py`, `figure_experiment.py` – the figures.

```
pip install -r requirements.txt
python -m pytest
python search.py film --random 500 --rounds 3 --children 12 && python search.py film --final 12
python search.py cell --random 500 --rounds 3 --children 12 && python search.py cell --final 12
python verify.py && python figure.py
python zigzag_study.py straight && python zigzag_study.py zigzag && python figure_zigzag.py
python fine_lines.py && python fine_lines.py more && python dvd.py && python layout.py && python figure_make.py
python dataset.py --until 1280 --workers 2
python surrogate.py test && python surrogate.py search && python surrogate.py final && python surrogate.py repeat
python pinn.py && python figure_learning.py
python experiment_tilt.py && python experiment_tilt.py compare
python experiment.py && python experiment.py walls && python experiment.py compare && python figure_experiment.py
```

## Checks

Energy conservation without loss (error below 1e-9), the textbook formula for a gold film, two values quoted for a
published metal-grating benchmark (0.7343 TE, 0.8485 TM; taken from a secondary source), the surface-plasmon position of a
shallow grating, and convergence of the winners when orders or angles are increased (changes up to 8 %).
The zigzag solver must also leave a flat film unchanged in sheared coordinates, agree with the line solver for straight
lines, give the same answer for turned lines and turned light, and conserve energy for a transparent zigzag.

## Limits

* No pillars and no nanogaps; gaps of a few nm can be far stronger.
* The search ignores light tilted along the lines (with the full cone the finest film chip gives ×30 instead of ×31).
* NA 0.2 is an assumption, not a measured value of a probe.
* Only the sample above the line tops is counted, not what sits inside the grooves.
* Smooth gold (real films are rough, see the measurements above) with Johnson & Christy constants, 30 % coverage of side walls, resist index 1.61: all assumed.
* The best 1000 nm film chip has the widest gap the search allowed (2000 nm), so a slightly better one may exist.
* No chemical enhancement, heating or sample damage.

## Related work

Topology-optimised SERS substrates with 20 nm features ([arXiv 2101.11352](https://arxiv.org/abs/2101.11352)); gold
double-wire gratings optimised for both excitation and emission ([arXiv 2308.01395](https://arxiv.org/abs/2308.01395));
gold-coated bullseye gratings, where the strongest field did not give the strongest Raman signal
([Nanomaterials 2025, 15, 1863](https://pmc.ncbi.nlm.nih.gov/articles/PMC12735832/)).

## License

MIT, see `LICENSE`.

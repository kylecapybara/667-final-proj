# CG4 branched polyethylene: extensional rheology scripts

Representative copies of the scripts, LAMMPS inputs and potentials used for the coarse-grained (CG4) branched polyethylene simulations and their rheology analysis. 

## Layout

- `simulation_setup/`: build initial branched-chain data files, prepare LAMMPS inputs, set up and run campaigns, generate checks.
- `analysis/`: analysis, summary, review and topology (entanglement linking) scripts. Also holds the modules that other scripts import.
- `plotting/`: all plotting scripts.
- `lammps_inputs/`: the LAMMPS input decks needed to reproduce the main results:
  - `in.full`: full-potential relaxation (DPD push-off, then tabulated CG4 potential).
  - `in.shear`: planar xy shear (SLLOD-style `fix deform`).
  - `in.uef`: uniaxial extension with `fix nvt/uef` (final extensional protocol).
  - `in.extensional`: one-rate uniaxial extension used for the architecture matrix.
  - `in.extension`, `in.extension2` to `in.extension6`: successive continuations of the balanced full-potential extension in the shear follow-up campaign. Each one restarts from the previous run.

  Preflight checks, the soft-potential smoke test, the temperature diagnostic, the cell-size replication checks, and the legacy SLLOD pilot were left out. They only validate setup, and their results are not part of the main dataset.
- `potentials/`: CG4 bead-spring table potential (`CG_CG.pot_new`), its LAMMPS input (`in.pe4cg`), and OPLS-derived bond and angle tables.

## Cross-folder imports

Some scripts import modules from another folder. Add `analysis/` to `PYTHONPATH` when running anything in `plotting/` or `simulation_setup/`:

```
export PYTHONPATH="$PWD/analysis:$PWD/simulation_setup:$PYTHONPATH"
```

- `plotting/plot_branch_count_trend.py` and `analysis/summarize_collection.py` import `summarize_pilot`.
- `plotting/plot_simulation_results.py` imports `analyze_relaxation`.
- `simulation_setup/prepare_extension6.py` imports `prepare_extension`.
- `analysis/analyze_extension6.py` imports `analyze_extension`, which imports `analyze_campaign_py27`.
- `analysis/linking.py` and `analysis/entanglement_linking.py` import `analyze_topology`.

## Notes

- Scripts and inputs were copied from different run folders. Each `in.*` file is a single example and may differ slightly from its siblings in other runs.
- The input decks reference the potential files by relative path, `../../potentials/...`, which assumes each input sits in a run folder two levels below a `potentials/` folder. Here the inputs are in `lammps_inputs/` and the potentials in `potentials/`, so the paths will need editing (or a matching folder structure) before they run. `potentials/in.pe4cg` also uses `../` paths, so it was written to run from a subfolder of `potentials/`, not from `potentials/` itself.
- Scripts were written for the cluster's LAMMPS build and file layout. Paths and job settings will need adjusting before reuse.

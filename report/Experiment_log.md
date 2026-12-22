# Experiment log

01. Inspect development intensities, histograms, neighborhoods and adjacency. See results/analysis.
02. Compare gamma, stretch, logarithm and negative transforms on dim regions and compressed ranges. See results/intensity.
03. Compare manual equalization against OpenCV and transformations. See results/histogram.
04. Sweep spatial kernels 3, 5, 7 and 9 and compare against OpenCV. See results/spatial.
05. Sweep cutoff bins 10, 30, 50, 100 and 150. Measure FFT reconstruction, ringing and processing times. See results/frequency.
06. Check 180 cases against library implementations. See results/metrics.
07. Compare 38 candidate configurations and nine baselines on each of 12 pages. See results/pipeline/configurations.json and tables. The original preset lookup preserves earlier configurations.
08. Freeze the selected settings in experiments/frozen.json. Run a supplementary three-order development comparison and the nine held-out conditions. See results/final/orders.csv, scores.csv and means.csv. Seeds are stored per page before case offsets. One run per condition. Processing time excludes metric computation. Run check_pairs for registration diagnostics and real pair scores. Unpaired outputs are reviewed visually.
09. UI smoke check using Streamlit AppTest with the development example. Preset and manual paths displayed four tabs without exceptions. Browser downloads were not independently tested.

The original environment is pinned in requirements.txt. The final review used Windows with Anaconda Python 3.13 and the project OpenCV binary. Runtime depends on the machine. The Git log is an export of existing commits. Later files are included as a working snapshot.

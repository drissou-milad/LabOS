# LabOS

### An AI-assisted platform for biological image analysis

LabOS is an experimental research platform designed to support the analysis of time-lapse microscopy images. It aims to bring several stages of biological image analysis into one workspace, helping researchers explore cellular activity and follow cell development over time.

![LabOS Logo](mvp/assets/logo.png)

## The Problem

Analyzing time-lapse microscopy images can involve repetitive and time-consuming tasks, including identifying cells, following their movement across frames, detecting possible division events, and organizing the resulting observations.

These stages are often handled through separate tools and workflows.

## The Solution

LabOS aims to provide an integrated environment for biological image analysis, combining:

- **Cell detection:** identifying candidate cells in microscopy images.
- **Cell tracking:** associating detected cells across successive frames.
- **Division analysis:** identifying potential cell division events.
- **Lineage visualization:** exploring relationships between tracked cells.
- **Analytics and reports:** reviewing analysis outputs and generating reports.

## Current Prototype

LabOS currently includes an operational experimental dashboard built with Python and Streamlit.

The prototype provides:

- Experiment creation and management.
- Dataset selection, including built-in synthetic examples.
- Analysis configuration.
- Cell detection and tracking workflows.
- Interactive visualization of available results.
- Analytics, lineage visualization, reports, and exports.
- Experiment history and activity timelines.

The included demonstration datasets are synthetic. They are intended to demonstrate the software workflow and must not be interpreted as biological validation or evidence of performance on real microscopy datasets.

## Innovation and Development

The project's objective is to bring image analysis, tracking, lineage exploration, and reporting together in a unified research workspace.

LabOS is under active development. Future work includes improving the analysis models, evaluating the platform on real biological datasets, and incorporating feedback from researchers.

## Technology

- Python
- Streamlit
- PyTorch (for model-based components)
- NumPy and SciPy
- scikit-image
- Zarr and tifffile
- Plotly and Matplotlib
- SQLite

## Demo

The public demonstration is available at: https://labos-demo.streamlit.app/

The current demonstration uses synthetic examples and is intended to showcase the prototype's workflow and interface.

## Project Status

**Prototype in development — experimental, not yet biologically validated.**

LabOS is an independently developed project.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).

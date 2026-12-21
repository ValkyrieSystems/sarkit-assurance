<div align="center">

<img src="https://raw.githubusercontent.com/ValkyrieSystems/sarkit/main/docs/source/_static/sarkit_logo.png" width=200>

[![PyPI - Version](https://img.shields.io/pypi/v/sarkit-assurance)](https://pypi.org/project/sarkit-assurance/)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/sarkit-assurance)
[![PyPI - License](https://img.shields.io/pypi/l/sarkit-assurance)](./LICENSE)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
<br>
[![Tests](https://github.com/ValkyrieSystems/sarkit-assurance/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ValkyrieSystems/sarkit-assurance/actions/workflows/tests.yml)

</div>

**sarkit-assurance** is a suite of SAR-related assurance tools in Python.

## Install
`sarkit-assurance` can be installed using pip:

```sh
$ python -m pip install sarkit-assurance
```

`sarkit-assurance` can also be installed using conda and the conda-forge channel:

```sh
$ conda install --channel conda-forge sarkit-assurance
```

## License
This repository is licensed under the [MIT license](./LICENSE).

## Features

### Command-line Interface Tools

Many of `sarkit-assurance`'s tools are run on the command line.
The available tools are discoverable via a single entrypoint:

```console
$ sarkit-assurance --help
$ ska --help  # abbreviated form
```

Tools may be invoked from this common entrypoint or from their module. The following are all equivalent:

```console
$ sarkit-assurance sicd_plot_metadata /path/to/sicd.nitf /path/to/output/directory
$ ska sicd_plot_metadata /path/to/sicd.nitf /path/to/output/directory
$ python -m sarkit_assurance.sicd_plot_metadata /path/to/sicd.nitf /path/to/output/directory
```

Directly accessing URLs is possible when [`smart_open`](https://pypi.org/project/smart-open/) is installed.

### CPHD and SIDD Thumbnail Generation
Generate thumbnails from CPHD signal arrays or SIDD product images.

* CPHD thumbnails can be generated based on channel(s) specified in the CLI along with the requested thumbnail size (in mebipixels).
* SIDD thumbnails can be generated based on image number along with the requested thumbnail size (in mebipixels).

### CRSD, CPHD, and SICD Metadata Plotting
Create HTML metadata plots from a CRSD, CPHD or SICD.

CRSD metadata plots can be generated based on receive channel(s) and transmit sequence(s) specified in the CLI. The user may also plot the fixed PVP/PPP parameters via the `--plot-fixed` flag.

Plots for CRSD include:
* antenna
* dwell
* image area
* locations on a map
* PPPs
* PVPs
* reference time frequency

CPHD metadata plots can be generated based on recieve channel(s) specified in the CLI. The user may also plot the fixed PVP parameters via the `--plot-fixed` flag or choose to plot support array data for all channels instead of just the specified channel using the `--all-support-arrays` flag.

Plots for CPHD include:
* antenna
* dwell
* image area
* image grid
* locations on a map
* PVPs
* support arrays
* timeline
* TOA and TOARate

SICD metadata plots can include plots of sample data via `--sample-data` flag specified in the CLI.

Plots for SICD include:
* claimed spatial frequency support
* collection and processing timeline information
* GeoData elements on a map
* ImageData
* PFA aperture
* Row and Col weights
* size and location of the segments
* spectral support
* TimeCOAPoly

Example:
```console
$ ska sicd_plot_metadata -c --sample-data http://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/ad%20hoc/Washington%2C%20DC/672ad2cf-2ba7-4774-a4f4-023c0767bef8/2023-04-30-14-49-27_UMBRA-05/2023-04-30-14-49-27_UMBRA-05_SICD.nitf /outdir
```

Produces a combined HTML with all of the available plots. Shown below is the Sampled Spacial Frequency Support plot, available using the `--sample-data` CLI option:

![metadata_plots](docs/images/metadata_plots.jpg)

### SICD and SIDD Chipping
Create an HTML file containing SICD or SIDD chips

Given a SICD or SIDD file and a GeoJSON file containing 3D point features describing target locations, these tools will output a set of chips based on the feature list in the GeoJSON.

Example using Umbra open data:
```console
$ python -m sarkit_assurance.sicd_chip_to_html http://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/ad%20hoc/Washington%2C%20DC/672ad2cf-2ba7-4774-a4f4-023c0767bef8/2023-04-30-14-49-27_UMBRA-05/2023-04-30-14-49-27_UMBRA-05_SICD.nitf target.json sicd_chip.html
```

`target.json`:
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "name": "Washington Monument",
        "category": "Monument"
      },
      "geometry": {
        "type": "Point",
        "coordinates": [-77.035263, 38.8895, -18.2]
      }
    },
    {
      "type": "Feature",
      "properties": {
        "name": "Smithsonian National Air and Space Museum",
        "category": "Museum"
      },
      "geometry": {
        "type": "Point",
        "coordinates": [-77.0199, 38.8882, -21.7]
      }
    }
  ]
}
```

The output `sicd_chip.html`:

![sicd_chip](docs/images/sicd_chip.jpg)

In addition, a user can obtain chips about a location corresponding to the brightest SICD pixel in the intersection
of the SICD and first SIDD image's ValidData regions via the joint chipping tool.

### CPHD and SICD IPR Analysis
Analyze target IPRs in a CPHD or SICD file

* CPHD IPR plots can be generated based on channel(s) specified in the CLI given a GeoJSON file containing 3D point features describing target locations.
* SICD IPR plots can be generated given a GeoJSON file containing 3D point features describing target locations.

Example using Umbra open data:
```console
$ python -m sarkit_assurance.sicd_chip_to_html http://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/ad%20hoc/Washington%2C%20DC/672ad2cf-2ba7-4774-a4f4-023c0767bef8/2023-04-30-14-49-27_UMBRA-05/2023-04-30-14-49-27_UMBRA-05_SICD.nitf target.json .
```

`target.json`:
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "name": "Washington Monument",
        "category": "Monument"
      },
      "geometry": {
        "type": "Point",
        "coordinates": [-77.035263, 38.8895, -18.2]
      }
    }
  ]
}
```
![ipr_analysis](docs/images/ipr_analysis.jpg)

## Contributing and Development
Contributions are welcome.
A few tips for getting started using [PDM](https://pdm-project.org/en/latest/) are below:

```shell
$ pdm install -G:all  # install SARkit-assurance with optional & dev dependencies
$ pdm run nox  # run lint and tests
```

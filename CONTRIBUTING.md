# Contributing to GMDFM

We welcome reproducible examples of forecasting errors, improvements to the input interfaces and comparisons on new systems. A small synthetic history is often enough to demonstrate a problem without exposing a private dataset.

## Set up a development environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
ruff format --check .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Once the dependencies are installed, the tests run offline using the packaged weights and locally generated histories.

## Report a prediction issue

Include the command or short Python example, the model's `weight_id` and the smallest input that reproduces the result. For a field prediction, include the topology, units and channel order used to build the request. For training problems, include the random seed, device and software versions that produced the behavior.

## Compare a method

Keep the history, forecast origin, horizon and observations available at the cutoff identical for every method. State which systems entered training and how you grouped correlated observations for scoring. Report the errors from a simple baseline alongside your method, including the systems where the baseline wins.

## Change the browser demo

```bash
python demo/build.py
python demo/check.py
```

Open `dist/GMDFM-Lab.html` locally to inspect the interface. The comparison script requires Node.js 18 or newer and checks the JavaScript kernels against Python on all four temporal examples. Commit changes to the source files in `demo/` and keep generated distribution files out of Git.

To preview the [live demo](https://fonatech.github.io/GMDFM/) locally, build the website and serve its parent directory over HTTP.

```bash
python demo/build.py --site dist/site
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open [the local site](http://127.0.0.1:8000/site/) to check that each training policy loads its weights on first use. With Chrome installed, run the browser checks in a second terminal from the same environment.

```bash
python -m pip install playwright
python demo/check_site.py http://127.0.0.1:8000/site/
```

## Submit a pull request

Explain the change, link a relevant issue when available and include a test that exercises the new behavior. For examples derived from an external dataset, link the source and explain which transformations produced the example. Keep source archives and local training outputs outside the patch to make experimental results easier to review.

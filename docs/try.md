---
hide:
  - toc
---

# Try FRECKLL

Choose a planet and watch its atmosphere change from chemical equilibrium until it settles, or for about 3,000 years. This runs the real FRECKLL in your browser using [Pyodide](https://pyodide.org/). The first run downloads about 32 MB.

<link rel="stylesheet" href="style.css">

<div class="try">
  <form id="try-settings">
    <label>Planet
      <select name="planet" autocomplete="off">
        <option value="gj1214b">GJ 1214 b, sub-Neptune</option>
        <option value="gj436b">GJ 436 b, warm Neptune</option>
        <option value="wasp39b">WASP-39 b, hot Saturn</option>
        <option value="hd189733b" selected>HD 189733 b, hot Jupiter</option>
        <option value="hd209458b">HD 209458 b, hot Jupiter</option>
      </select>
    </label>
    <label>Temperature <output id="try-temperature-value"></output>
      <input type="range" name="temperature" min="500" max="2000" step="1" value="1209" autocomplete="off">
    </label>
    <label>Vertical mixing <output id="try-kzz-value"></output>
      <input type="range" name="kzz" min="6" max="12" step="1" value="9" autocomplete="off">
    </label>
    <label>Metallicity <output id="try-metallicity-value"></output>
      <input type="range" name="metallicity" min="-1" max="2" step="0.1" value="0" autocomplete="off">
    </label>
    <label>Carbon to oxygen ratio <output id="try-co_ratio-value"></output>
      <input type="range" name="co_ratio" min="0.1" max="2" step="0.05" value="0.45" autocomplete="off">
    </label>
    <label class="try-check">
      <input type="checkbox" name="starlight" autocomplete="off">
      <span>Starlight <small>Adds photochemistry, with a larger network. Takes a few times longer.</small></span>
    </label>
    <div class="try-buttons">
      <button id="try-run">Run</button>
      <button id="try-stop" type="button" disabled>Stop</button>
    </div>
  </form>
  <div class="try-card" id="try-plot-card">
    <p id="try-status" role="status">Press Run to start.</p>
    <label class="try-time">Time: <output id="try-time">not started</output>
      <input type="range" id="try-step" min="0" max="0" value="0" disabled autocomplete="off">
    </label>
    <div id="try-legend" role="group" aria-label="Show or hide molecules"></div>
    <div class="try-plot">
      <svg id="try-plot" viewBox="0 0 640 400" tabindex="0" role="img" aria-label="Abundance of each molecule at each pressure. Use the up and down arrow keys to read values."></svg>
      <div id="try-tooltip" hidden></div>
    </div>
    <details id="try-table">
      <summary>Show as a table</summary>
      <table><tbody id="try-table-body"></tbody></table>
    </details>
  </div>
</div>

<script type="module" src="app.js"></script>

## What to look for

- **Equilibrium:** drag the time slider to the start to see the atmosphere before mixing and starlight change it.
- **Mixing:** run with weak mixing and then with strong mixing. Strong mixing carries CH₄ and NH₃ up from the deep atmosphere faster than reactions can destroy them.
- **Carbon to oxygen ratio:** above 1, carbon takes up most of the oxygen as CO. H₂O drops and HCN increases.
- **Starlight:** ultraviolet light breaks molecules high in the atmosphere, which releases H and makes HCN.

## How it differs from the full version

- Running on browsers is slower than running on your computer. The full version can solve the full network in 9 seconds, while this version takes about 30 seconds.
- It uses 40 layers and an analytic temperature profile ([Guillot 2010](https://doi.org/10.1051/0004-6361/200913396)).
- It has the [Venot2020](https://www.aanda.org/articles/aa/full_html/2020/02/aa36697-19/aa36697-19.html) networks: the reduced one, or the full one with photolysis. The full version includes the chemistry of [Veillet](https://arxiv.org/abs/2505.12152) which includes sulphur.
- GJ 1214 b uses the starlight of GJ 436, a similar star.
- The steps are chosen to reach the steady state quickly, so times are approximate.

For your own planets, [install FRECKLL](installation.md) and see the [examples](examples.md).

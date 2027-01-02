// Runs FRECKLL away from the page, so the page stays responsive
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const status = (text) => postMessage({ type: "status", text });

async function load() {
  status("Loading Python…");
  const python = await loadPyodide();
  status("Loading NumPy, SciPy and Astropy…");
  await python.loadPackage(
    ["numpy", "scipy", "astropy", "h5py", "pyyaml", "micropip"],
    { messageCallback: () => {} },
  );
  status("Loading FRECKLL…");
  // Without dependencies, as numba is not available for Pyodide
  await python.runPythonAsync(`
import micropip
await micropip.install(["molmass==2027.1.1", "freckll==0.1.0"], deps=False)
`);
  const response = await fetch(new URL("freckll_web.py", import.meta.url));
  if (!response.ok) throw new Error("Could not load freckll_web.py");
  python.FS.writeFile("freckll_web.py", await response.text());
  return python.pyimport("freckll_web");
}

const loading = load();

onmessage = async ({ data }) => {
  try {
    const freckll = await loading;
    status("Starting…");
    freckll.run(JSON.stringify(data), (message) =>
      postMessage(JSON.parse(message)),
    );
  } catch (error) {
    postMessage({ type: "error", text: String(error.message ?? error) });
  }
};

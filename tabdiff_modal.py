import modal, subprocess, os

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "ctgan")
         .add_local_file("tabdiff.py", "/root/tabdiff.py"))
app = modal.App("tabdiff", image=image)
vol = modal.Volume.from_name("tabdiff-out", create_if_missing=True)

@app.function(gpu="A100-40GB", timeout=24 * 3600, volumes={"/out": vol})
def run(preset: str = "QUICK"):
    try:
        subprocess.run(["python", "/root/tabdiff.py"], cwd="/out", check=True,
                       env={**os.environ, "PRESET": preset, "MPLBACKEND": "Agg"})
    finally:
        vol.commit()

@app.local_entrypoint()
def main(preset: str = "QUICK"):
    run.remote(preset)
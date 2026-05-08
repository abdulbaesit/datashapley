"""Extract all plot images from the Jupyter notebook as PNG files."""
import json, base64, os

notebook_path = "Shapley_Extension.ipynb"
output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)

with open(notebook_path, "r") as f:
    nb = json.load(f)

plot_index = 0
for cell_idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    for out in cell.get("outputs", []):
        img_data = None
        if out.get("output_type") == "display_data":
            img_data = out.get("data", {}).get("image/png")
        elif out.get("output_type") == "execute_result":
            img_data = out.get("data", {}).get("image/png")
        if img_data:
            plot_index += 1
            # img_data may be a string or list of strings
            if isinstance(img_data, list):
                img_data = "".join(img_data)
            filename = os.path.join(output_dir, f"plot_{plot_index:02d}.png")
            with open(filename, "wb") as img_f:
                img_f.write(base64.b64decode(img_data))
            # Get cell source first line as label
            src = "".join(cell.get("source", []))
            label = src.split("\n")[0][:80]
            print(f"Extracted plot_{plot_index:02d}.png  (cell {cell_idx}: {label})")

print(f"\nDone. Extracted {plot_index} plots to '{output_dir}/' directory.")

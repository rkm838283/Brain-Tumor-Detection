set -euo pipefail

# Some checkouts contain only the Git LFS pointer.
if grep -aq '^version https://git-lfs.github.com/spec/v1' efficient.h5; then
  digest=$(sed -n 's/^oid sha256://p' efficient.h5)
  url="https://media.githubusercontent.com/media/rkm838283/Brain-Tumor-Detection/${RENDER_GIT_COMMIT:-main}/efficient.h5"
  curl -fsSL --retry 3 "$url" -o efficient.h5.download
  echo "$digest  efficient.h5.download" | sha256sum -c -
  mv efficient.h5.download efficient.h5
fi

pip install --no-cache-dir streamlit tensorflow-cpu==2.21.0 keras==3.13.2 numpy pillow
python -c "from tensorflow.keras.models import load_model; print(load_model('efficient.h5', compile=False).input_shape)"

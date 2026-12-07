#!/usr/bin/env bash
# Stage the hosted Linux coverage job's locked inputs before CMake runs.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <new dependency staging directory>" >&2
  exit 2
fi
source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
manifest="$source_root/dependency-manifest.json"
python3 -B "$source_root/scripts/validation/dependency_manifest.py" --file "$manifest"
mkdir -- "$1"
cd -- "$1"
deps=$(pwd -P)
mkdir archives

fetch_locked() {
  local id=$1 archive=$2 url sha256 asset
  asset=$(python3 -B - "$manifest" "$id" <<'PY'
import json
from pathlib import Path
import sys

manifest, dependency_id = sys.argv[1:]
dependencies = json.loads(Path(manifest).read_bytes())["dependencies"]
matches = [item for item in dependencies if item["id"] == dependency_id]
if len(matches) != 1 or matches[0]["integrity"]["status"] != "verified":
    sys.exit(f"Expected one verified asset for {dependency_id}")
asset = matches[0]
print(asset["source"]["url"], asset["integrity"]["sha256"], sep="\t")
PY
  )
  IFS=$'\t' read -r url sha256 <<< "$asset"
  curl --fail --location --retry 3 --output "archives/$archive" "$url"
  printf '%s  %s\n' "$sha256" "archives/$archive" | sha256sum --check --strict
}

fetch_locked libtorch-primary-linux-cpu libtorch.zip
fetch_locked onnxruntime-linux-x64 ort.tgz
fetch_locked openssl-bundle-signing openssl.tar.gz
fetch_locked nanopb-native-telemetry nanopb.tar.gz
fetch_locked nlohmann-json json.tar.xz
fetch_locked sqlite sqlite.zip
fetch_locked googletest googletest.zip
fetch_locked tinyxml2 tinyxml2-11.0.0.tar.gz
fetch_locked yaml-cpp yaml-cpp-0.9.0.tar.gz

unzip -q archives/libtorch.zip
unzip -q archives/sqlite.zip
unzip -q archives/googletest.zip
tar -xzf archives/ort.tgz
tar -xzf archives/openssl.tar.gz
mkdir nanopb
tar -xzf archives/nanopb.tar.gz --strip-components=1 -C nanopb
tar -xJf archives/json.tar.xz
tar -xzf archives/tinyxml2-11.0.0.tar.gz
tar -xzf archives/yaml-cpp-0.9.0.tar.gz

# DataImageDependencies.cmake also verifies these archives at its fixed paths.
image_downloads="$source_root/third_party/downloads"
mkdir -p "$image_downloads"
for archive in tinyxml2-11.0.0.tar.gz yaml-cpp-0.9.0.tar.gz; do
  if [ -e "$image_downloads/$archive" ] || [ -L "$image_downloads/$archive" ]; then
    cmp "archives/$archive" "$image_downloads/$archive"
  else
    cp "archives/$archive" "$image_downloads/$archive"
  fi
done

(
  cd openssl-3.5.9
  ./Configure linux-x86_64 no-shared no-tests --prefix="$deps/openssl" --libdir=lib
  make -j2
  make install_sw
)

cat > dependencies.cmake <<EOF
set(JYPPX_LIUDING_ONNX_RUNTIME_ROOT [==[$deps/onnxruntime-linux-x64-1.23.2]==] CACHE PATH "")
set(JYPPX_LIUDING_OPENSSL_ROOT [==[$deps/openssl]==] CACHE PATH "")
set(JYPPX_LIUDING_NANOPB_SOURCE_DIR [==[$deps/nanopb]==] CACHE PATH "")
set(JYPPX_LIUDING_TELEMETRY_HTTP_CURL_ROOT /usr CACHE PATH "")
set(FETCHCONTENT_SOURCE_DIR_JYPPX_IMAGE_TINYXML2 [==[$deps/tinyxml2-11.0.0]==] CACHE PATH "")
set(FETCHCONTENT_SOURCE_DIR_JYPPX_IMAGE_YAML [==[$deps/yaml-cpp-yaml-cpp-0.9.0]==] CACHE PATH "")
EOF
sha256sum dependencies.cmake | cut -d' ' -f1 > dependencies.sha256

python3 -B - "$deps" > offline-inputs.json <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
sources = {
    "jyppx_nlohmann_json": ("json.tar.xz", "json"),
    "jyppx_sqlite": ("sqlite.zip", "sqlite-amalgamation-3540100"),
    "googletest": ("googletest.zip", "googletest-1.14.0"),
}
print(json.dumps({
    "schema_version": 1,
    "kind": "jyppx-coverage-offline-inputs",
    "init_cache_sha256": (root / "dependencies.sha256").read_text().strip(),
    "fetchcontent": {
        name: {"archive": str(root / "archives" / archive), "source_root": str(root / source)}
        for name, (archive, source) in sources.items()
    },
}, indent=2))
PY
sha256sum offline-inputs.json | cut -d' ' -f1 > offline-inputs.sha256

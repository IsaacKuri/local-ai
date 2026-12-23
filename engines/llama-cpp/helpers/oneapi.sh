# shellcheck shell=bash
# engines/llama-cpp/helpers/oneapi.sh — finds the installed oneAPI. Sourced by engine.sh and deps.sh.
#
# Intel oneAPI: what is really installed, not what the package names or the `latest` links say. An apt
# upgrade can bring a newer runtime of a component without its compiler or headers.
IK_ONEAPI_DIR="${IK_ONEAPI_DIR:-/opt/intel/oneapi}"
# ik_oneapi_has <component> <version>  -> 0 if that version can build (not runtime only)
ik_oneapi_has() {
  local d="$IK_ONEAPI_DIR/$1/$2"
  case "$1" in
    compiler) [[ -x "$d/bin/icx" && -x "$d/bin/icpx" ]] ;;
    mkl)      [[ -f "$d/include/oneapi/mkl.hpp" && -e "$d/lib/libmkl_sycl_blas.so" && -e "$d/lib/libmkl_core.so" ]] ;;
    dnnl)     [[ -f "$d/include/oneapi/dnnl/dnnl.hpp" && -e "$d/lib/libdnnl.so" ]] ;;
    *) return 1 ;;
  esac
}
# ik_oneapi_pick <component> [preferred-version]  newest complete version ("" if none); the preferred
# one when it is complete
ik_oneapi_pick() {
  local d v
  if [[ -n "${2:-}" ]] && ik_oneapi_has "$1" "$2"; then echo "$2"; return 0; fi
  for d in "$IK_ONEAPI_DIR/$1"/[0-9]*/; do
    v="$(basename "$d")"
    if ik_oneapi_has "$1" "$v"; then echo "$v"; fi
  done | sort -V | tail -n 1
}

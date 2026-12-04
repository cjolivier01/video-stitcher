#!/usr/bin/env bash
# FFmpeg development files the Rust bindings can build against, for hosts where
# the system's cannot be used. The installed FFmpeg stays untouched.
#
# NVIDIA's Jetson `ffmpeg` package owns the libav* headers and pkg-config files
# in /usr. It is built without libswscale and adds a pixel format upstream
# FFmpeg does not have, and `ffmpeg-next` compiles against neither. On such a
# host this unpacks the distribution's own FFmpeg -dev packages into a private
# prefix, whose `run` launcher points pkg-config at them. What is built that way
# loads the distribution's FFmpeg libraries, which install next to NVIDIA's.
#
# Everywhere else the launcher runs its command unchanged.
set -euo pipefail
ensure=0
if [[ ${1:-} == --ensure ]]; then
  ensure=1
  shift
fi
if [[ $# != 1 || -z $1 ]]; then
  echo "Usage: $0 [--ensure] NEW_PRIVATE_PREFIX" >&2
  exit 2
fi
prefix=$1
[[ $prefix == /* ]] || prefix=$PWD/$prefix
if ((!ensure)) && [[ -e $prefix ]]; then
  echo "Use a new private prefix." >&2
  exit 2
fi

# Why `ffmpeg-next` cannot build against the FFmpeg pkg-config finds. Prints
# nothing when it can.
ffmpeg_problem() {
  local library include_dir built_for found
  for library in libavutil libavcodec libavformat libswscale; do
    if ! pkg-config --exists "$library"; then
      echo "pkg-config finds no $library"
      return
    fi
  done
  include_dir=$(pkg-config --variable=includedir libavutil)
  if grep -q AV_PIX_FMT_NVBUFSURFACE "$include_dir/libavutil/pixfmt.h" 2>/dev/null; then
    echo "its AVPixelFormat has NVIDIA's AV_PIX_FMT_NVBUFSURFACE, which upstream FFmpeg lacks"
    return
  fi
  # libswscale.pc names the libavutil of the FFmpeg release it was built with.
  built_for=$(pkg-config --print-requires --print-requires-private libswscale |
    sed -n 's/^libavutil >= \([0-9][0-9]*\)\..*/\1/p')
  built_for=${built_for%%$'\n'*}
  found=$(pkg-config --modversion libavutil)
  found=${found%%.*}
  if [[ -n $built_for && $built_for != "$found" ]]; then
    echo "its libswscale is from another FFmpeg release (built for libavutil $built_for, found $found)"
  fi
}

# Stock development files come from the distribution's packages, so only an apt
# host can replace its own.
mode=system
problem=
if [[ $(uname -s) == Linux ]] && command -v apt-get >/dev/null &&
    command -v dpkg-deb >/dev/null && command -v pkg-config >/dev/null; then
  problem=$(ffmpeg_problem)
  if [[ -n $problem ]]; then
    mode=stock
  fi
fi

if ((ensure)) && [[ -e $prefix ]]; then
  if [[ -x $prefix/run && -f $prefix/build-info.txt ]]; then
    if grep -Fxq "FFmpeg development files: stock" "$prefix/build-info.txt"; then
      # Good whatever the system FFmpeg is, while the libraries it links are installed.
      cache_valid=1
      for link in "$prefix"/usr/lib/*/lib*.so; do
        [[ -e $link ]] || cache_valid=0
      done
      if ((cache_valid)); then
        printf 'Using existing private stock FFmpeg development files: %s\n' "$prefix"
        exit 0
      fi
    elif grep -Fxq "FFmpeg development files: system" "$prefix/build-info.txt"; then
      if [[ $mode == system ]]; then
        echo "Using the system FFmpeg development files."
        exit 0
      fi
      echo "The system FFmpeg can no longer build the Rust bindings: $problem." >&2
    fi
  fi
  echo "Existing FFmpeg setup is incomplete or stale: $prefix" >&2
  echo "Remove it or use a new FFMPEG_PREFIX." >&2
  exit 2
fi

mkdir -p -- "$(dirname -- "$prefix")"
work=$(mktemp -d "$(dirname -- "$prefix")/.reco-ffmpeg-XXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -- "$work/result"

if [[ $mode == system ]]; then
  cat > "$work/result/run" <<'LAUNCHER'
#!/usr/bin/env bash
# The system FFmpeg development files are used as they are.
exec "$@"
LAUNCHER
  echo "FFmpeg development files: system" > "$work/result/build-info.txt"
else
  packages=(libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev
    libavfilter-dev libavdevice-dev)
  # libavfilter.pc requires libpostproc where the distribution still builds it.
  postproc_candidate=$(apt-cache policy libpostproc-dev | sed -n 's/^  Candidate: //p')
  if [[ -n $postproc_candidate && $postproc_candidate != "(none)" ]]; then
    packages+=(libpostproc-dev)
  fi
  mkdir -- "$work/debs"
  (cd -- "$work/debs" && apt-get download "${packages[@]}")
  version=
  for package_file in "$work/debs"/*.deb; do
    package_version=$(dpkg-deb -f "$package_file" Version)
    if [[ -n $version && $package_version != "$version" ]]; then
      echo "The distribution's FFmpeg -dev packages disagree on their version: $version and $package_version." >&2
      exit 2
    fi
    version=$package_version
    dpkg-deb -x "$package_file" "$work/result"
  done

  pkgconfig_dirs=("$work/result"/usr/lib/*/pkgconfig)
  pkgconfig_dir=${pkgconfig_dirs[0]}
  if [[ ${#pkgconfig_dirs[@]} != 1 || ! -f $pkgconfig_dir/libavutil.pc ]]; then
    echo "Unexpected layout in the distribution's FFmpeg -dev packages." >&2
    exit 2
  fi
  system_include_dir=$(sed -n 's/^includedir=//p' "$pkgconfig_dir/libavutil.pc")
  system_library_dir=$(sed -n 's/^libdir=//p' "$pkgconfig_dir/libavutil.pc")
  if grep -q AV_PIX_FMT_NVBUFSURFACE "$work/result$system_include_dir/libavutil/pixfmt.h"; then
    echo "The distribution's FFmpeg -dev packages are NVIDIA's build as well." >&2
    exit 2
  fi

  # Link against the installed libraries: the ones a built binary loads.
  missing=()
  for link in "$work/result$system_library_dir"/lib*.so; do
    target=$(readlink -- "$link") || target=
    if [[ ! $target =~ ^(lib[a-z]+\.so\.[0-9]+)\.[0-9]+\.[0-9]+$ ]]; then
      echo "Unexpected library link in the distribution's FFmpeg -dev packages: $link -> $target" >&2
      exit 2
    fi
    soname=${BASH_REMATCH[1]}
    if [[ -e $system_library_dir/$soname ]]; then
      ln -sfn -- "$system_library_dir/$soname" "$link"
    else
      missing+=("$soname")
    fi
  done
  if ((${#missing[@]})); then
    echo "The distribution's FFmpeg libraries are not installed: ${missing[*]}" >&2
    echo "Install them with: sudo apt-get install ${packages[*]}" >&2
    exit 2
  fi

  escaped_prefix=$(printf '%s' "$prefix" | sed 's/[\\&#]/\\&/g')
  sed -i -E "s#^(prefix|libdir|includedir)=/usr#\1=$escaped_prefix/usr#" "$pkgconfig_dir"/*.pc
  {
    echo '#!/usr/bin/env bash'
    echo '# Points pkg-config at the stock FFmpeg development files beside this launcher.'
    # shellcheck disable=SC2016  # The launcher expands these, not this script.
    printf 'export PKG_CONFIG_PATH=%q${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}\n' \
      "$prefix$system_library_dir/pkgconfig"
    echo 'exec "$@"'
  } > "$work/result/run"
  {
    echo "FFmpeg development files: stock"
    echo "Package version: $version"
    echo "Packages: ${packages[*]}"
    echo "System FFmpeg not used because: $problem"
  } > "$work/result/build-info.txt"
fi
chmod +x "$work/result/run"

if [[ $(uname -s) == Linux ]]; then
  mv -T -- "$work/result" "$prefix"
else
  mv -- "$work/result" "$prefix"
fi
if [[ $mode == system ]]; then
  echo "Using the system FFmpeg development files."
else
  printf 'The system FFmpeg cannot build the Rust bindings: %s.\n' "$problem"
  printf 'Private stock FFmpeg development files (%s) ready: %q\n' "$version" "$prefix"
  printf 'Outside make: %q/run COMMAND [ARGUMENTS...]\n' "$prefix"
fi

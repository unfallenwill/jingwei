#!/bin/sh
# The release build substitutes the tag before publishing this script.
(
set -eu
set +x
umask 077
tag='@TAG@'
base="https://github.com/unfallenwill/jingwei/releases/download/$tag"
bin="${HOME:?}/.local/bin"
config="$HOME/.jingwei/settings.json"
fail() { printf 'jingwei: %s\n' "$*" >&2; exit 1; }

case $(uname -s) in
    Linux) os=linux ;;
    Darwin) os=macos ;;
    *) fail 'Unsupported OS. See https://github.com/unfallenwill/jingwei/blob/main/docs/development.md' ;;
esac
arch=$(uname -m)
if [ "$os" = macos ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
    arch=arm64
fi
case "$arch" in
    x86_64|amd64) arch=x86_64 ;;
    arm64|aarch64) arch=aarch64 ;;
    *) fail "Unsupported CPU: $arch. See https://github.com/unfallenwill/jingwei/blob/main/docs/development.md" ;;
esac
asset="jingwei-$os-$arch"
command -v curl >/dev/null || fail 'Install curl first.'
if command -v sha256sum >/dev/null; then
    checksum() { sha256sum < "$1"; }
elif command -v shasum >/dev/null; then
    checksum() { shasum -a 256 < "$1"; }
else
    fail 'Install sha256sum or shasum first.'
fi

mkdir -p "$bin"
tmp=$(mktemp -d "$bin/.jingwei.XXXXXXXX")
tty_state=''
cleanup() {
    if [ -n "$tty_state" ]; then stty "$tty_state" <&3 || true; fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
fetch() {
    curl -fsSL "$base/$1" -o "$tmp/$1"
    [ "$1" != SHA256SUMS ] || return 0
    expected=$(awk -v name="$1" '$2 == name && NF == 2 { print $1 }' "$tmp/SHA256SUMS")
    actual=$(checksum "$tmp/$1")
    [ "${actual%% *}" = "$expected" ] || fail "SHA-256 mismatch: $1"
}

fetch SHA256SUMS
fetch "$asset"
if [ ! -e "$config" ] && [ ! -L "$config" ]; then fetch settings.example.json; fi
chmod 755 "$tmp/$asset"
[ "$("$tmp/$asset" --version)" = "jingwei ${tag#v}" ] || fail 'Invalid executable version.'
[ ! -d "$bin/jingwei" ] || fail "$bin/jingwei is a directory."
mv -f "$tmp/$asset" "$bin/jingwei"
printf 'Installed jingwei %s at %s/jingwei\n' "$tag" "$bin"

configure() {
    printf 'Configure your model? [Y/n] ' >&3
    IFS= read -r answer <&3 || return 0
    case "$answer" in n|N|no|No) return 0 ;; esac
    printf 'Base URL [https://api.anthropic.com]: ' >&3
    IFS= read -r url <&3 || return 0
    url=${url:-https://api.anthropic.com}
    printf '%s\n' "$url" | grep -Eq '^https?://[^/@?#[:space:]]+(/[^?#[:space:]]*)?$' || fail 'Invalid base URL. Re-run the installer.'
    printf 'Model ID: ' >&3
    IFS= read -r model <&3 || return 0
    case "$model" in ''|*[[:space:][:cntrl:]]*) fail 'Invalid model ID. Re-run the installer.' ;; esac
    tty_state=$(stty -g <&3)
    stty -echo <&3
    printf 'API key (hidden): ' >&3
    IFS= read -r key <&3 || exit 1
    stty "$tty_state" <&3
    tty_state=''
    printf '\n' >&3
    case "$key" in *[[:cntrl:]]*) fail 'Invalid API key.' ;; esac
    case "$key" in *[![:space:]]*) ;; *) fail 'Missing API key.' ;; esac
    # Read values on stdin. Never pass the key as an argument to a child process.
    printf '%s\n' "$url" "$model" "$key" | awk '
        function escape(s,    i,c,out) {
            for(i=1;i<=length(s);i++) {
                c=substr(s,i,1)
                if(c=="\\" || c=="\"") out=out "\\"
                out=out c
            }
            return out
        }
        NR==FNR { value[NR]=escape($0); next }
        {
            while (match($0,/https:\/\/api.anthropic.com|YOUR_MODEL|YOUR_API_KEY/)) {
                token=substr($0,RSTART,RLENGTH)
                printf "%s%s",substr($0,1,RSTART-1),value[token=="YOUR_MODEL"?2:token=="YOUR_API_KEY"?3:1]
                $0=substr($0,RSTART+RLENGTH)
            }
            print
        }' - "$tmp/settings.example.json" > "$tmp/config"
    unset key
    source_file="$tmp/config"
}

if [ -f "$tmp/settings.example.json" ]; then
    source_file="$tmp/settings.example.json"
    if ( : <>/dev/tty ) 2>/dev/null; then
        exec 3<>/dev/tty
        configure
    fi
    mkdir -p "$HOME/.jingwei"
    (set -C; cat "$source_file" > "$config") || fail "Cannot create $config"
    if [ "$source_file" = "$tmp/config" ]; then
        printf 'Saved %s\n' "$config"
    else
        printf 'Edit %s before starting jingwei.\n' "$config"
    fi
else
    printf 'Kept existing %s\n' "$config"
fi
case ":$PATH:" in
    *":$bin:"*) ;;
    *) case "${SHELL##*/}" in
        fish) echo 'Add to PATH: fish_add_path "$HOME/.local/bin"' ;;
        zsh) echo 'Add to ~/.zshrc: export PATH="$HOME/.local/bin:$PATH"' ;;
        *) echo 'Add to ~/.bashrc or ~/.profile: export PATH="$HOME/.local/bin:$PATH"' ;;
    esac ;;
esac
printf 'Run %s/jingwei in your project.\n' "$bin"
)

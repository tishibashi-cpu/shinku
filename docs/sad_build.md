---
myst:
  html_meta:
    description: "Build SAD on macOS, Linux or Windows (WSL) for Shinku, without graphics, and check that it works."
---

# Building SAD

Shinku runs SAD in the background and needs none of its graphics. Built without them, as below, SAD needs only a few tools
and about a minute. For SAD with its windows and plots, see its own `INSTALL`.

**Take the tag `shinku-0.1.3`, not the default branch of the fork.** What `shinku-sadcheck` finds
([what it means](sadcheck.md)):

| Version of SAD | Direction of the photons (theory 1) | Exit / entrance ramp (theory 1) | Exit code |
|---|---|---|---|
| tag `shinku-0.1.3` | 0.9957 | 1.000 | 0 |
| default branch `master` | 1.991 | 2.866 | 1 |

The name of the tag is that of the first Shinku tested with it; it also belongs to later versions.

The commands use the version that Shinku is tested with (see [Getting started](getting_started.md)) and a folder
`~/shinku-work`; any other works if its path has no spaces.

| System | State |
|---|---|
| macOS, Apple silicon | built and checked on macOS 27 with gcc 16 |
| Linux, x86-64 | built and checked on a new Ubuntu 24.04 with gcc 13 |
| Windows | not tested; see [below](#windows) |

## macOS

Apple's command line tools, and gfortran and GNU make from [Homebrew](https://brew.sh):

```bash
xcode-select --install          # "already installed" is fine
brew install gcc make python@3.13
```

Get SAD and build it. The remark about a "detached HEAD" is normal: a fixed version was asked for.

```bash
mkdir -p ~/shinku-work && cd ~/shinku-work
git clone --branch shinku-0.1.3 https://github.com/tishibashi-cpu/SAD.git
cd SAD
mkdir -p "obj/$(bin/HostArch)"
gmake -j4 all OSTYPE=darwin USE_X11=NO USE_TCLTK=NO USE_PYTHON=NO 2>&1 | tee build.log
```

`gmake` is the GNU make from Homebrew; the `make` of Apple is an old version. Go on with [the check](#check).

## Linux

On Ubuntu or Debian:

```bash
sudo apt update
sudo apt install git gfortran make bison python3-venv
```

On other systems, install the packages with git, gcc, gfortran, GNU make, `yacc` (bison), the header `crypt.h` and Python
3.10 or later. Then:

```bash
mkdir -p ~/shinku-work && cd ~/shinku-work
git clone --branch shinku-0.1.3 https://github.com/tishibashi-cpu/SAD.git
cd SAD
mkdir -p "obj/$(bin/HostArch)"
make -j4 all USE_X11=NO USE_TCLTK=NO USE_PYTHON=NO 2>&1 | tee build.log
```

## Windows

Neither SAD nor Shinku has been tried on Windows, and there is no ready-built Shinku for it. What should work is
Linux inside Windows (WSL 2): in PowerShell as administrator,

```powershell
wsl --install -d Ubuntu-24.04
```

then, in the Ubuntu window, everything as [for Linux](#linux). Keep the files in the home folder of Ubuntu, not under
`/mnt/c`. If you try it, please [tell us](https://github.com/tishibashi-cpu/shinku/issues) how it went.

## Check

The build prints many warnings. The commands above end without an error even if the build stopped, because of `tee`; with
`set -o pipefail` in front of them they do not. It worked if this shows a file, and if both checks below say `ok`:

```bash
ls -l ~/shinku-work/SAD/obj/*/sad1.exe
```

Make a Python environment for Shinku, on Linux with

```bash
cd ~/shinku-work && python3 -m venv venv
```

and on macOS with the Python from Homebrew:

```bash
cd ~/shinku-work && "$(brew --prefix python@3.13)/bin/python3.13" -m venv venv
```

Install Shinku in it, and get the examples:

```bash
. venv/bin/activate
pip install "shinku-sim[plot]"
git clone https://github.com/tishibashi-cpu/shinku.git
```

Say where SAD is, and compare its radiation with theory:

```bash
export SHINKU_SAD=~/shinku-work/SAD/bin/gs
shinku-sadcheck --no-cache
```

Both lines should say `ok` ([what they mean](sadcheck.md)):

```
  ok      tphrec_direction: value 0.9957 (theory 1, builds that differ 2)
  ok      tbende_exit_ramp: value 1 (theory 1, builds that differ 2.87)
```

A whole calculation, from the lattice to the pressure, in less than a minute:

```bash
cd shinku
shinku run examples/run/ring.toml -o ring_out
```

Among other things it prints, on macOS and Linux alike:

```
pressure after 1000 A h
  mean on the beam [Pa]           H2         CO        H2O      total
  range                     3.33e-07   4.38e-07   9.11e-10   7.72e-07
  bend                      3.36e-07   2.15e-08   7.36e-10   3.58e-07
  mask                      4.64e-07   1.28e-06    1.6e-09   1.75e-06
```

Another version of Shinku may differ a little. Open `ring_out/light.html` in a browser to see the light on the wall.

In a new terminal, two lines are needed again:

```bash
. ~/shinku-work/venv/bin/activate
export SHINKU_SAD=~/shinku-work/SAD/bin/gs
```

## When it does not work

| Message | What to do |
|---|---|
| `config.mk: Directory nonexistent` or `No such file or directory` | the line `mkdir -p "obj/$(bin/HostArch)"` was left out: with `-j4` the build can write there before the folder exists |
| `yacc: No such file or directory` | install `bison`, then run the `make` line again |
| `gfortran: command not found` | macOS: `brew install gcc`; Linux: install `gfortran` |
| anything else | the first line with `Error` or `***` in `build.log` says where it stopped |

After changing the compiler or its options, delete the folder `obj` and build again from the `mkdir` line.
The author of Shinku may not be able to answer questions about SAD itself.

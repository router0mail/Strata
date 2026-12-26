Two-card probe for Windows 10 / 11 (64-bit), one NVIDIA and one AMD card

1. Unpack the whole zip into a folder.
2. Start RUN-ME.bat. Windows may warn about an unknown program: "More info", then "Run anyway".
3. After one to two minutes it names one file, probe-log.txt. Please send that file back.

It needs the normal drivers of both cards, nothing else. It installs nothing and does not go online.
No test keeps a card busy for longer than 0.2 seconds at a time, also when you close the window half-way.

rshm_probe_nvidia.exe and rshm_probe_amd.exe are built from the Strata project's sources (MIT, see LICENSE.txt).
The other .dll files are AMD's HIP runtime (MIT; amd_comgr: Apache 2.0 with LLVM exceptions) and Microsoft's C++ runtime, unchanged.

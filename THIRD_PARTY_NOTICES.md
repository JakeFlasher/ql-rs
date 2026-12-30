# Third-Party Notices

## Local Cargo dependencies

The [dependency manifest](scripts/local_dependencies.toml) pins the two source
checkouts used by Cargo. The upstream files contain the license text and
additional notices for [implied-vol 2.1.0](https://github.com/nakashima-hikaru/implied-vol/blob/c0ecb7c45d144ccebf5b411fef6568030cebd04a/LICENSE)
and [volsurf 4.0.1](https://github.com/volsurf-rs/volsurf/blob/d085ab7ab58f90bbf2c8923e36ee1924b2ee0bee/LICENSE).

## Error function coefficients

The SIMD error functions in [ql-ad](crates/ql-ad/src/scalar.rs) use the
piecewise rational approximations from [fdlibm](https://netlib.org/fdlibm/s_erf.c).
The following notice appears in `libm` 0.2.16, `src/math/erf.rs`.

    Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

    Developed at SunPro, a Sun Microsystems, Inc. business.
    Permission to use, copy, modify, and distribute this
    software is freely granted, provided that this notice
    is preserved.

## Joe and Kuo Sobol Direction Numbers

Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution.
* Neither the names of the copyright holders nor the names of the
  University of New South Wales and the University of Waikato
  and its contributors may be used to endorse or promote products derived
  from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## `sobol` Rust Package (`1.0.2`)

BSD 3-Clause License

Copyright (c) 2020, Weston Siegenthaler
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Sobol Initialization Tables and Calendar Holiday Tables (via QuantLib)

Sobol direction-number tables (`crates/ql-mc/src/sobol_families.rs` and
`crates/ql-mc/src/sobol_families.bin`, covering Jäckel, Bratley–Fox /
Sobol'–Levitan, Lemieux–Cieslak–Luttmer, and Joe–Kuo `D5`/`D7`/`Kuo`/`Kuo2`/`Kuo3`
from `ql/math/randomnumbers/sobolrsg.cpp`; see Peter Jäckel, *Monte Carlo Methods
in Finance*, §8.3, P. Bratley & B. L. Fox, *ACM TOMS* 14 (1988), C. Lemieux,
M. Cieslak & K. Luttmer (2004), and S. Joe & F. Y. Kuo, *ACM TOMS* 29 (2003) and
*SIAM J. Sci. Comput.* 30 (2008)) and market calendar holiday rules adapted from
[QuantLib](https://github.com/lballabio/QuantLib/blob/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/LICENSE.TXT)
(`ql/time/calendars/`) are covered by the following notice.

Copyright (C) 2000–2026 The QuantLib Contributors (including RiskMap srl,
StatPro Italia srl, Ferdinando Ametrano, Luigi Ballabio, Klaus Spanderen,
Mark Joshi, Peter Caspers, and contributors).

QuantLib includes code taken from Peter Jäckel's book *Monte Carlo Methods in Finance*,
software developed by the University of Chicago as Operator of Argonne National Laboratory,
and a set of numbers provided by Stephen Joe and Frances Kuo under a BSD-style license.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the names of the copyright holders nor the names of the QuantLib
  Group and its contributors may be used to endorse or promote products
  derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

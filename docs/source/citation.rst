
========
Citation
========

Cite the software using the author metadata in ``CITATION.cff``: Rohit Goswami, ORCID `0000-0002-2393-8056 <https://orcid.org/0000-0002-2393-8056>`__.

.. ookcite-cite::
   :cff: ../../CITATION.cff
   :heading: Cite rgsafemath
   :collection: rgsafemath

:doc:`Search the method papers <reference/bibliography>` and export your selection.

:download:`Download the companion BibTeX bibliography </references.bib>`

Algorithmic foundations
-----------------------

1. Ogita, Rump, and Oishi, *SIAM J. Sci. Comput.* 26(6), 1955--1988, 2005.
   `doi:10.1137/030601818 <https://doi.org/10.1137/030601818>`_.
   Error-free transformations (``Sum2``, ``Dot2``, ``SumK``, ``DotK``).

2. K. Ozaki, Y. Uchino, and T. Imamura,
   *The International Journal of High Performance Computing Applications*, 2026.
   `doi:10.1177/10943420261467787 <https://doi.org/10.1177/10943420261467787>`_.
   Ozaki Scheme II CRT matrix multiplication (``ozaki2_gemm``, ``ozaki2_dot``).

3. J. Demmel and H. D. Nguyen, *IEEE Trans. Comput.* 64(7), 2060--2070, 2015.
   `doi:10.1109/TC.2014.2345391 <https://doi.org/10.1109/TC.2014.2345391>`_.
   Rank- and permutation-invariant superaccumulator (``ReproAcc``).

4. P. Blanchard, D. J. Higham, and N. J. Higham, *IMA J. Numer. Anal.* 41(4),
   2311--2330, 2021.
   `doi:10.1093/imanum/draa038 <https://doi.org/10.1093/imanum/draa038>`_.
   Shifted compensated log-sum-exp (``log_sum_exp_certified``).

5. Y. Nakatsukasa, O. Sète, and L. N. Trefethen, *SIAM J. Sci. Comput.* 40(3),
   A1494--A1522, 2018.
   `doi:10.1137/16M1106122 <https://doi.org/10.1137/16M1106122>`_.
   AAA rational approximation guiding the single-branch Möbius (11,11)
   ``erfcx_certified`` kernel.

6. Ozaki-II, xsum, Cholesky, and Kernel Tuner foundations (``references.bib``):

   - R. M. Neal, fast exact summation, arXiv:1505.05571.

   - C. Collange, D. Defour, S. Graillat, and R. Iakymchuk, ExBLAS.
     *Parallel Comput.* 49, 83--97, 2015.
     `doi:10.1016/j.parco.2015.09.001 <https://doi.org/10.1016/j.parco.2015.09.001>`_.

   - Y. Uchino, GEMMul8, RIKEN Center for Computational Science.

   - S. Kawakami and D. Takahashi, Ozaki-II fast-mode scaling, arXiv:2606.29129.

   - C. Brower, P. Caday, and J. Gunnels, NVIDIA 1-ESC, arXiv:2611.19008.

   - E. Carson and Y. Ma, adaptive Ozaki-II block LU, arXiv:2612.11504.

   - S. Kulkarni, J. W. Demmel, and L. Grigori, adaptive Cholesky,
     arXiv:2611.19687.

   - X. Ren, OzII-RescaleBE chained tensor products, arXiv:2610.05059.

   - H. Zhang, Metal-Ozaki-FP64 on Apple Silicon, arXiv:2612.18788.

   - B. van Werkhoven, Kernel Tuner, *FGCS* 90, 347--358, 2019.
     `doi:10.1016/j.future.2018.08.004 <https://doi.org/10.1016/j.future.2018.08.004>`_.

   - M. Gates, J. Kurzak, A. Charara, A. YarKhan, and J. Dongarra, SLATE.
     *Proc. SC '19*, pp. 1--18, 2019.
     `doi:10.1145/3295500.3356223 <https://doi.org/10.1145/3295500.3356223>`_.

   - N. Al Awar and S. Y. Singanaboina, NVIDIA CCCL determinism.
     NVIDIA Technical Blog, 5 March 2026.

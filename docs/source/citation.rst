
========
Citation
========

Cite the software using the author metadata in ``CITATION.cff``: Rohit Goswami, ORCID `0000-0002-2393-8056 <https://orcid.org/0000-0002-2393-8056>`__.

.. ookcite-cite::
   :cff: ../../CITATION.cff
   :heading: Cite rgsafemath

:download:`Download the companion BibTeX bibliography </references.bib>`

Algorithmic foundations
-----------------------

1. T. Ogita, S. M. Rump, and S. Oishi, *SIAM J. Sci. Comput.* 26(6), 1955--1988, 2005.
   `doi:10.1137/030601818 <https://doi.org/10.1137/030601818>`_.
   Error-free transformations (``Sum2``, ``Dot2``, ``SumK``, ``DotK``).

2. K. Ozaki, Y. Uchino, and T. Imamura, *Numerical Algorithms*, 2025.
   `doi:10.1007/s11075-025-02096-2 <https://doi.org/10.1007/s11075-025-02096-2>`_.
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

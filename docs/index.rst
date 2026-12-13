kurDISTANCE
===========

A Python package written in C for computing time-series distance measures.

**kurDISTANCE** is a high-performance Python package for computing time series distance metrics. The core computational logic is implemented in C to ensure maximum speed and memory efficiency.

The package consists of functions for computing 62 different time-series distance metrics, divided into 3 modules based on their type. Besides applying for two time-series arrays, kurDISTANCE allows the user to compute distances pairwisely for all signals in an input dataset. For elastic measures, the user receives both the distance and a cost matrix, which can be input in the ``best_path`` function for finding the optimal warping path.

All elastic and lock-step metrics are implemented and described according to the paper *A Survey on Time-Series Distance Measures* [1]_. Trend-Based Euclidean Distance and the proposed Derivative-Based Euclidean Distance are distinguished in a separate module as they are described in my master's thesis *Interpretable time series classification for brain activity* [2]_.

.. Wklejanie pełnej zawartości sekcji bezpośrednio na stronę główną
.. include:: features.rst
.. include:: installation.rst
.. include:: quickstart.rst
.. include:: bibliography.rst

.. Ukryte drzewo dla sekcji projektu (tworzy linki w pasku bocznym)
.. toctree::
   :maxdepth: 2
   :caption: Project Details:
   :hidden:

   features
   installation
   quickstart
   bibliography

.. Ukryte drzewo dla API (dostępne TYLKO z paska bocznego)
.. toctree::
   :maxdepth: 2
   :caption: Full API Reference:
   :hidden:

   api_elastic
   api_lock_step
   api_trend_based
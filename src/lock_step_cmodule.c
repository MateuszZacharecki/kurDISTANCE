#define PY_SSIZE_T_CLEAN
#define ln_2 0.6931471805599453
#include <Python.h>
#include <omp.h>
#include <math.h>

// PyArray_* functions:
#include <numpy/arrayobject.h>
#include <numpy/ndarrayobject.h>
#include <numpy/ndarraytypes.h>
#include <numpy/arrayscalars.h>
#include <numpy/ufuncobject.h>

#include "math_utils.h"


// ============================================================================
// TIME-SERIES DISTANCE MEASURES
// ============================================================================

// Category: Minkowski

double euclidean(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _square(x[i] - y[i]);
    return _sqrt(dist);
}

double manhattan(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _abs(x[i] - y[i]);
    return dist;
}

double minkowski(const double* x, const double* y, size_t n, double p) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _pow(_abs(x[i] - y[i]), p);
    return _pow(dist, 1.0 / p);
}

double chebyshev(const double* x, const double* y, size_t n) {
    double max = 0.0;
    for (size_t i=0; i<n; i++) {
        double abs = _abs(x[i] - y[i]);
        if (abs > max) max = abs;
    }
    return max;
}


// Category: L1

double sorensen(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += _abs(x[i] - y[i]);
        denominator += (x[i] + y[i]);
    }
    return numerator / denominator;
}

double gower(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _abs(x[i] - y[i]);
    return dist / n;
}

double soergel(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += _abs(x[i] - y[i]);
        denominator += _max(x[i], y[i]);
    }
    return numerator / denominator;
}

double kulczynski(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += _abs(x[i] - y[i]);
        denominator += _min(x[i], y[i]);
    }
    return numerator / denominator;
}

double canberra(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_abs(x[i] - y[i]) / (x[i] + y[i]));
    return dist;
}

double lorentzian(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_log(1 + _abs(x[i] - y[i])));
    return dist;
}


// Category: Intersection

double intersection(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _abs(x[i] - y[i]);
    return dist / 2.0;
}

double wave_hedges(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_abs(x[i] - y[i]) / _max(x[i], y[i]));
    return dist / 2.0;
}

double czekanowski(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += _min(x[i], y[i]);
        denominator += (x[i] + y[i]);
    }
    return 1.0 - 2.0 * numerator / denominator;
}

double motyka(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += _min(x[i], y[i]);
        denominator += (x[i] + y[i]);
    }
    return 1.0 - numerator / denominator;
}

double tanimoto(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += (_max(x[i], y[i]) - _min(x[i], y[i]));
        denominator += _max(x[i], y[i]);
    }
    return numerator / denominator;
}


// Category: Inner Product

double inner_product(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += x[i] * y[i];
    return dist;
}

double harmonic_mean(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (x[i] * y[i] / (x[i] + y[i]));
    return 2.0 * dist;
}

double kumar_hassebrook(const double* x, const double* y, size_t n) {
    double el1 = 0.0;
    double el2 = 0.0;
    for (size_t i=0; i<n; i++) {
        el1 += (x[i] * y[i]);
        el2 += (_square(x[i]) + _square(y[i]));
    }
    return el1 / (el2 - el1);
}

double jaccard(const double* x, const double* y, size_t n) {
    double el1 = 0.0;
    double el2 = 0.0;
    double el3 = 0.0;
    for (size_t i=0; i<n; i++) {
        el1 += (x[i] * y[i]);
        el2 += (_square(x[i]) + _square(y[i]));
        el3 += _square(x[i] - y[i]);
    }
    return el3 / (el2 - el1);
}

double cosine(const double* x, const double* y, size_t n) {
    double el1 = 0.0;
    double el2 = 0.0;
    double el3 = 0.0;
    for (size_t i=0; i<n; i++) {
        el1 += (x[i] * y[i]);
        el2 += _square(x[i]);
        el3 += _square(y[i]);
    }
    return 1 - el1 / (_sqrt(el2) * _sqrt(el3));
}

double dice(const double* x, const double* y, size_t n) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i=0; i<n; i++) {
        numerator += _square(x[i] - y[i]);
        denominator += (_square(x[i]) + _square(y[i]));
    }
    return numerator / denominator;
}


// Category: Square Chord

double fidelity(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _sqrt(x[i] * y[i]);
    return dist;
}

double bhattacharyya(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _sqrt(x[i] * y[i]);
    return _log(dist);
}

double squared_chord(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _square(_sqrt(x[i]) - _sqrt(y[i]));
    return dist;
}

double hellinger(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _square(_sqrt(x[i]) - _sqrt(y[i]));
    return _sqrt(2.0 * dist);
}

double matusita(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _square(_sqrt(x[i]) - _sqrt(y[i]));
    return _sqrt(dist);
}


// Category: Squared L2

double squared_euclidean(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _square(x[i] - y[i]);
    return dist;
}

double clark(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += _square(_abs(x[i] - y[i]) / (x[i] + y[i]));
    return _sqrt(dist);
}

double neyman_chisq(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / x[i]);
    return dist;
}

double pearson_chisq(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / y[i]);
    return dist;
}

double squared_chisq(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / (x[i] + y[i]));
    return dist;
}

double divergence(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / _square(x[i] + y[i]));
    return 2.0 * dist;
}

double additive_symmetric_chisq(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) * (x[i] + y[i]) / (x[i] * y[i]));
    return dist;
}

double probabilistic_symmetric_chisq(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / (x[i] + y[i]));
    return 2.0 * dist;
}


// Category: Entropy

double kullback_leibler(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i=0; i<n; i++) {
        sum_x += x[i];
        sum_y += y[i];
    }
    for (size_t i=0; i<n; i++) dist += ((x[i] / sum_x) * _log((x[i] / sum_x) / (y[i] / sum_y)));
    return dist;
}

double jeffreys(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i=0; i<n; i++) {
        sum_x += x[i];
        sum_y += y[i];
    }
    for (size_t i=0; i<n; i++) dist += (((x[i] / sum_x) - (y[i] / sum_y)) * _log((x[i] / sum_x) / (y[i] / sum_y)));
    return dist;
}

double k_divergence(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i=0; i<n; i++) {
        sum_x += x[i];
        sum_y += y[i];
    }
    for (size_t i=0; i<n; i++) dist += ((x[i] / sum_x) * _log(2.0 * (x[i] / sum_x) / ((x[i] / sum_x) + (y[i] / sum_y))));
    return dist;
}

double topsoe(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i=0; i<n; i++) {
        sum_x += x[i];
        sum_y += y[i];
    }
    for (size_t i=0; i<n; i++) dist += ((x[i] / sum_x) * _log(2.0 * (x[i] / sum_x) / ((x[i] / sum_x) + (y[i] / sum_y))) + (y[i] / sum_y) * _log(2.0 * (y[i] / sum_y) / ((x[i] / sum_x) + (y[i] / sum_y))));
    return dist;
}

double jensen_shannon(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i=0; i<n; i++) {
        sum_x += x[i];
        sum_y += y[i];
    }
    for (size_t i=0; i<n; i++) dist += ((x[i] / sum_x) * _log(2.0 * (x[i] / sum_x) / ((x[i] / sum_x) + (y[i] / sum_y))) + (y[i] / sum_y) * _log(2.0 * (y[i] / sum_y) / ((x[i] / sum_x) + (y[i] / sum_y))));
    return dist / 2.0;
}

double jensen_difference(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i=0; i<n; i++) {
        sum_x += x[i];
        sum_y += y[i];
    }
    for (size_t i=0; i<n; i++) dist += (((x[i] / sum_x) * _log((x[i] / sum_x)) + (y[i] / sum_y) * _log((y[i] / sum_y))) / 2.0 - ((x[i] / sum_x) + (y[i] / sum_y)) / 2.0 * _log(((x[i] / sum_x) + (y[i] / sum_y)) / 2.0));
    return dist;
}


// Category: Vicissitude

double vicis_wave_hedges(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_abs(x[i] - y[i]) / _min(x[i], y[i]));
    return dist;
}

double emanon_2(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / _square(_min(x[i], y[i])));
    return dist;
}

double emanon_3(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / _min(x[i], y[i]));
    return dist;
}

double emanon_4(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) dist += (_square(x[i] - y[i]) / _max(x[i], y[i]));
    return dist;
}

double max_symmetric_chisq(const double* x, const double* y, size_t n) {
    double el1 = 0.0;
    double el2 = 0.0;
    for (size_t i=0; i<n; i++) {
        el1 += (_square(x[i] - y[i]) / x[i]);
        el2 += (_square(x[i] - y[i]) / y[i]);
    }
    return _max(el1, el2);
}

double min_symmetric_chisq(const double* x, const double* y, size_t n) {
    double el1 = 0.0;
    double el2 = 0.0;
    for (size_t i=0; i<n; i++) {
        el1 += (_square(x[i] - y[i]) / x[i]);
        el2 += (_square(x[i] - y[i]) / y[i]);
    }
    return _min(el1, el2);
}


// Category: Combination

double taneja(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) {
        if (_abs(x[i] - y[i]) >= 1e-7) dist += ((x[i] + y[i]) * _log((x[i] + y[i]) / (2.0 * _sqrt(x[i] * y[i]))));
    }
    return dist / 2.0;
}

double kumar_johnson(const double* x, const double* y, size_t n) {
    double dist = 0.0;
    for (size_t i=0; i<n; i++) {
        dist += (_square(_square(x[i]) - _square(y[i])) / _sqrt(_pow((x[i] * y[i]), 3)));
    }
    return dist / 2.0;
}

double avg_l1_linf(const double* x, const double* y, size_t n) {
    double max = 0.0;
    double sum = 0.0;
    for (size_t i=0; i<n; i++) {
        double abs = _abs(x[i] - y[i]);
        if (abs > max) max = abs;
        sum += abs;
    }
    return (sum + max) / 2.0;
}


// Category: Other

double dissim(const double* x, const double* y, size_t n) {
    double total_integral = 0.0;
    for (size_t k=0; k<n-1; k++) {
        double x0 = x[k];
        double x1 = x[k+1];
        double y0 = y[k];
        double y1 = y[k+1];
        double u = x1 - x0;
        double v = y1 - y0;
        double d0 = x0 - y0;
        double dv = u - v;
        double c = d0 * d0;
        double b = 2.0 * d0 * dv;
        double a = dv * dv;
        size_t sub_steps = 10;
        double dt_sub = 1.0 / sub_steps;
        double interval_sum = 0.5 * (_sqrt(c) + _sqrt(a + b + c));
        for (size_t i=1; i<sub_steps; i++) {
            double t = i * dt_sub;
            double val = (a * t * t) + (b * t) + c;
            interval_sum += _sqrt(val);
        }
        total_integral += interval_sum * dt_sub;
    }
    return total_integral;
}

double pcc(const double* x, const double* y, size_t n) {
    double mean_x = 0.0;
    double mean_y = 0.0;
    double el1 = 0.0;
    double el2 = 0.0;
    double el3 = 0.0;
    for (size_t i=0; i<n; i++) {
        mean_x += x[i];
        mean_y += y[i];
    }
    mean_x = mean_x / n;
    mean_y = mean_y / n;
    for (size_t i=0; i<n; i++) {
        el1 += ((x[i] - mean_x) * (y[i] - mean_y));
        el2 += _square(x[i] - mean_x);
        el3 += _square(y[i] - mean_y);
    }
    return el1 / (_sqrt(el2) * _sqrt(el3));
}

double acd(const double* x, const double* y, size_t n, size_t max_lag) {
    double* R_x = malloc(max_lag * sizeof(double));
    double* R_y = malloc(max_lag * sizeof(double));
    double mean_x = 0.0;
    double mean_y = 0.0;
    double var_x = 0.0;
    double var_y = 0.0;
    double cov_x = 0.0;
    double cov_y = 0.0;
    if (R_x == NULL || R_y == NULL) {
        free(R_x);
        free(R_y);
        return 0.0;
    }
    for (size_t i=0; i<n; i++) {
        mean_x += x[i];
        mean_y += y[i];
    }
    mean_x = mean_x / n;
    mean_y = mean_y / n;
    for (size_t i=0; i<n; i++) {
        var_x = _square(x[i] - mean_x);
        var_y = _square(y[i] - mean_y);
    }
    var_x = var_x / n;
    var_y = var_y / n;
    for (size_t tau=0; tau<max_lag; tau++) {
        size_t count = n - tau;
        for (size_t i=0; i<count; i++) {
            cov_x += (x[i] - mean_x) * (x[i + tau] - mean_x);
            cov_y += (y[i] - mean_y) * (y[i + tau] - mean_y);
        }
        cov_x /= count;
        cov_y /= count;
        if (var_x == 0.0) R_x[tau] = 0;
        else R_x[tau] = cov_x / var_x;
        if (var_y == 0.0) R_y[tau] = 0;
        else R_y[tau] = cov_y / var_y;
    }
    double result = euclidean(R_x, R_y, max_lag);
    free(R_x);
    free(R_y);
    return result;
}

double md(const double* x, const double* y, size_t n_x, size_t n_y) {
    size_t num = 5;
    double min = x[0]; 
    double max = x[0];
    size_t u;
    size_t v;
    size_t* trans_counts = malloc(num * num * sizeof(size_t));
    size_t* state_counts = malloc(num * sizeof(size_t));
    double* trans_prob = malloc(num * num * sizeof(double));
    double likelihood_score = 1.0;
    if (trans_counts == NULL || state_counts == NULL || trans_prob == NULL) {
        free(trans_counts);
        free(state_counts);
        free(trans_prob);
        return 0.0;
    }
    for (size_t i=0; i<n_x; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
    }
    for (size_t i=0; i<n_y; i++) {
        if (y[i] < min) min = y[i];
        if (y[i] > max) max = y[i];
    }
    min -= 0.0001;
    max += 0.0001;
    for (size_t i=0; i<num; i++) {
        state_counts[i] = 0;
        for (size_t j=0; j<num; j++) {
            trans_counts[i * num + j] = 0;
        }
    }
    for (size_t i=0; i<n_x-1; i++) {
        if (max == min) {
            u = 0;
            v = 0;
        }
        u = (size_t)((x[i] - min) / (max - min) * num);
        if (u >= num) u = num - 1;
        if (u < 0) u = 0;
        v = (size_t)((x[i+1] - min) / (max - min) * num);
        if (v >= num) v = num - 1;
        if (v < 0) v = 0;
        trans_counts[u * num + v]++;
        state_counts[u]++;
    }
    for (size_t i=0; i<num; i++) {
        for (size_t j=0; j<num; j++) {
            trans_prob[i * num + j] = (double)(trans_counts[i * num + j] + 1) / (state_counts[i] + num);
        }
    }
    for (size_t i=0; i<n_y-1; i++) {
        if (max == min) {
            u = 0;
            v = 0;
        }
        u = (size_t)((y[i] - min) / (max - min) * num);
        if (u >= num) u = num - 1;
        if (u < 0) u = 0;
        v = (size_t)((y[i+1] - min) / (max - min) * num);
        if (v >= num) v = num - 1;
        if (v < 0) v = 0;
        likelihood_score *= trans_prob[u * num + v];
    }
    free(trans_counts);
    free(state_counts);
    free(trans_prob);
    return (1.0 / (likelihood_score + 0.0000001)) - 1.0;
}


// ============================================================================
// PYTHON WRAPPER UTILITIES
// ============================================================================

#define PY_DISTANCE_MEASURE(NAME) \
    static PyObject* py_##NAME(PyObject* self, PyObject* args) { \
        if (PyTuple_Size(args) != 2) \
            return PyErr_Format(PyExc_TypeError, "Expected 2 arguments (array, array)"); \
         \
        PyObject* args0 = PyTuple_GetItem(args, 0); \
        PyObject* args1 = PyTuple_GetItem(args, 1); \
        if (!args0 || !args1) return NULL; \
 \
        if (!PyArray_Check(args0) || !PyArray_Check(args1)) \
            return PyErr_Format(PyExc_RuntimeError, "Expected numpy arrays"); \
 \
        const PyArrayObject* _x = (const PyArrayObject*)args0; \
        const PyArrayObject* _y = (const PyArrayObject*)args1; \
        if (PyArray_NDIM(_x) != 1 || PyArray_NDIM(_y) != 1) \
            return PyErr_Format(PyExc_TypeError, "Expected 1D numpy arrays"); \
\
        if (PyArray_TYPE(_x) != NPY_DOUBLE || PyArray_TYPE(_y) != NPY_DOUBLE) \
            return PyErr_Format(PyExc_RuntimeError, "Expected numpy double-typed arrays"); \
 \
        if (!PyArray_IS_C_CONTIGUOUS(_x) || !PyArray_IS_C_CONTIGUOUS(_y)) \
            return PyErr_Format(PyExc_RuntimeError, "Expected contiguous arrays"); \
 \
        if (PyArray_SIZE(_x) != PyArray_SIZE(_y)) \
            return PyErr_Format(PyExc_ValueError, "Expected same size arrays"); \
 \
        const double* x = PyArray_DATA(_x); \
        const double* y = PyArray_DATA(_y); \
        size_t n = PyArray_SIZE(_x); \
\
        for (size_t i=0; i<n; i++) { \
            if (isnan(x[i]) || isnan(y[i])) { \
                return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values"); \
            } \
        } \
 \
        return PyFloat_FromDouble(NAME(x, y, n)); \
    }

PY_DISTANCE_MEASURE(euclidean)
PY_DISTANCE_MEASURE(manhattan)
PY_DISTANCE_MEASURE(chebyshev)
PY_DISTANCE_MEASURE(sorensen)
PY_DISTANCE_MEASURE(gower)
PY_DISTANCE_MEASURE(soergel)
PY_DISTANCE_MEASURE(kulczynski)
PY_DISTANCE_MEASURE(canberra)
PY_DISTANCE_MEASURE(lorentzian)
PY_DISTANCE_MEASURE(intersection)
PY_DISTANCE_MEASURE(wave_hedges)
PY_DISTANCE_MEASURE(czekanowski)
PY_DISTANCE_MEASURE(motyka)
PY_DISTANCE_MEASURE(tanimoto)
PY_DISTANCE_MEASURE(inner_product)
PY_DISTANCE_MEASURE(harmonic_mean)
PY_DISTANCE_MEASURE(kumar_hassebrook)
PY_DISTANCE_MEASURE(jaccard)
PY_DISTANCE_MEASURE(cosine)
PY_DISTANCE_MEASURE(dice)
PY_DISTANCE_MEASURE(fidelity)
PY_DISTANCE_MEASURE(bhattacharyya)
PY_DISTANCE_MEASURE(squared_chord)
PY_DISTANCE_MEASURE(hellinger)
PY_DISTANCE_MEASURE(matusita)
PY_DISTANCE_MEASURE(squared_euclidean)
PY_DISTANCE_MEASURE(clark)
PY_DISTANCE_MEASURE(neyman_chisq)
PY_DISTANCE_MEASURE(pearson_chisq)
PY_DISTANCE_MEASURE(squared_chisq)
PY_DISTANCE_MEASURE(divergence)
PY_DISTANCE_MEASURE(additive_symmetric_chisq)
PY_DISTANCE_MEASURE(probabilistic_symmetric_chisq)
PY_DISTANCE_MEASURE(vicis_wave_hedges)
PY_DISTANCE_MEASURE(emanon_2)
PY_DISTANCE_MEASURE(emanon_3)
PY_DISTANCE_MEASURE(emanon_4)
PY_DISTANCE_MEASURE(max_symmetric_chisq)
PY_DISTANCE_MEASURE(min_symmetric_chisq)
PY_DISTANCE_MEASURE(taneja)
PY_DISTANCE_MEASURE(kumar_johnson)
PY_DISTANCE_MEASURE(avg_l1_linf)
PY_DISTANCE_MEASURE(dissim)
PY_DISTANCE_MEASURE(pcc)

#if defined(_MSC_VER)
    #define OMP_PARALLEL_PRAGMA __pragma(omp parallel for schedule(dynamic) private(j, result))
#else
    #define OMP_PARALLEL_PRAGMA _Pragma("omp parallel for schedule(dynamic) private(j, result)")
#endif

#define PY_DISTANCE_PAIRWISE_MEASURE(NAME) \
    static PyObject* py_pairwise_##NAME(PyObject* self, PyObject* args) {\
        if (PyTuple_Size(args) != 1)\
            return PyErr_Format(PyExc_TypeError, "Expected 1 argument");\
    \
        PyObject* args0 = PyTuple_GetItem(args, 0);\
        if (!args0) return NULL;\
    \
        if (!PyArray_Check(args0) || PyArray_NDIM((PyArrayObject*)args0) != 2)\
            return PyErr_Format(PyExc_TypeError, "Expected a 2D numpy array");\
    \
        const PyArrayObject* _D = (const PyArrayObject*)args0;\
        if (PyArray_TYPE(_D) != NPY_DOUBLE)\
            return PyErr_Format(PyExc_RuntimeError, "Expected a 2D numpy double-typed array");\
    \
        if (!PyArray_IS_C_CONTIGUOUS(_D))\
            return PyErr_Format(PyExc_RuntimeError, "Expected a 2D contiguous array");\
    \
        const double* D = PyArray_DATA(_D);\
        size_t n = PyArray_DIM(_D, 0);\
        size_t len = PyArray_DIM(_D, 1);\
        size_t total = n * len; \
        for (size_t i=0; i<total; i++) { \
            if (isnan(D[i])) { \
                return PyErr_Format(PyExc_ValueError, "Expected a 2D array with non-NA values"); \
            } \
        } \
    \
        npy_intp dims[2] = {n, n};\
        PyObject* py_dists = PyArray_SimpleNew(2, dims, NPY_DOUBLE);\
        if (!py_dists) return PyErr_NoMemory();\
        double* dist_matrix = PyArray_DATA((PyArrayObject*)py_dists);\
    \
        int i; \
        int j; \
        double result; \
    \
        Py_BEGIN_ALLOW_THREADS \
        \
        OMP_PARALLEL_PRAGMA \
        for (i=0; i<(int)n; i++) {\
            for (j=i; j<(int)n; j++) {\
                const double* x = D + (i * len);\
                const double* y = D + (j * len);\
                result = NAME(x, y, len);\
                dist_matrix[i * n + j] = result;\
                dist_matrix[j * n + i] = result;\
            }\
        }\
    \
        Py_END_ALLOW_THREADS\
    \
        return py_dists;\
    }

PY_DISTANCE_PAIRWISE_MEASURE(euclidean)
PY_DISTANCE_PAIRWISE_MEASURE(manhattan)
PY_DISTANCE_PAIRWISE_MEASURE(chebyshev)
PY_DISTANCE_PAIRWISE_MEASURE(sorensen)
PY_DISTANCE_PAIRWISE_MEASURE(gower)
PY_DISTANCE_PAIRWISE_MEASURE(soergel)
PY_DISTANCE_PAIRWISE_MEASURE(kulczynski)
PY_DISTANCE_PAIRWISE_MEASURE(canberra)
PY_DISTANCE_PAIRWISE_MEASURE(lorentzian)
PY_DISTANCE_PAIRWISE_MEASURE(intersection)
PY_DISTANCE_PAIRWISE_MEASURE(wave_hedges)
PY_DISTANCE_PAIRWISE_MEASURE(czekanowski)
PY_DISTANCE_PAIRWISE_MEASURE(motyka)
PY_DISTANCE_PAIRWISE_MEASURE(tanimoto)
PY_DISTANCE_PAIRWISE_MEASURE(inner_product)
PY_DISTANCE_PAIRWISE_MEASURE(harmonic_mean)
PY_DISTANCE_PAIRWISE_MEASURE(kumar_hassebrook)
PY_DISTANCE_PAIRWISE_MEASURE(jaccard)
PY_DISTANCE_PAIRWISE_MEASURE(cosine)
PY_DISTANCE_PAIRWISE_MEASURE(dice)
PY_DISTANCE_PAIRWISE_MEASURE(fidelity)
PY_DISTANCE_PAIRWISE_MEASURE(bhattacharyya)
PY_DISTANCE_PAIRWISE_MEASURE(squared_chord)
PY_DISTANCE_PAIRWISE_MEASURE(hellinger)
PY_DISTANCE_PAIRWISE_MEASURE(matusita)
PY_DISTANCE_PAIRWISE_MEASURE(squared_euclidean)
PY_DISTANCE_PAIRWISE_MEASURE(clark)
PY_DISTANCE_PAIRWISE_MEASURE(neyman_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(pearson_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(squared_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(divergence)
PY_DISTANCE_PAIRWISE_MEASURE(additive_symmetric_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(probabilistic_symmetric_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(vicis_wave_hedges)
PY_DISTANCE_PAIRWISE_MEASURE(emanon_2)
PY_DISTANCE_PAIRWISE_MEASURE(emanon_3)
PY_DISTANCE_PAIRWISE_MEASURE(emanon_4)
PY_DISTANCE_PAIRWISE_MEASURE(max_symmetric_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(min_symmetric_chisq)
PY_DISTANCE_PAIRWISE_MEASURE(taneja)
PY_DISTANCE_PAIRWISE_MEASURE(kumar_johnson)
PY_DISTANCE_PAIRWISE_MEASURE(avg_l1_linf)
PY_DISTANCE_PAIRWISE_MEASURE(dissim)
PY_DISTANCE_PAIRWISE_MEASURE(pcc)

#define PY_DISTANCE_ENTROPY_MEASURE(NAME) \
    static PyObject* py_##NAME(PyObject* self, PyObject* args) { \
        if (PyTuple_Size(args) != 2) \
            return PyErr_Format(PyExc_TypeError, "Expected 2 arguments (array, array)"); \
         \
        PyObject* args0 = PyTuple_GetItem(args, 0); \
        PyObject* args1 = PyTuple_GetItem(args, 1); \
        if (!args0 || !args1) return NULL; \
 \
        if (!PyArray_Check(args0) || !PyArray_Check(args1)) \
            return PyErr_Format(PyExc_RuntimeError, "Expected numpy arrays"); \
 \
        const PyArrayObject* _x = (const PyArrayObject*)args0; \
        const PyArrayObject* _y = (const PyArrayObject*)args1; \
        if (PyArray_NDIM(_x) != 1 || PyArray_NDIM(_y) != 1) \
            return PyErr_Format(PyExc_TypeError, "Expected 1D numpy arrays"); \
\
        if (PyArray_TYPE(_x) != NPY_DOUBLE || PyArray_TYPE(_y) != NPY_DOUBLE) \
            return PyErr_Format(PyExc_RuntimeError, "Expected numpy double-typed arrays"); \
 \
        if (!PyArray_IS_C_CONTIGUOUS(_x) || !PyArray_IS_C_CONTIGUOUS(_y)) \
            return PyErr_Format(PyExc_RuntimeError, "Expected contiguous arrays"); \
 \
        if (PyArray_SIZE(_x) != PyArray_SIZE(_y)) \
            return PyErr_Format(PyExc_ValueError, "Expected same size arrays"); \
 \
        const double* x = PyArray_DATA(_x); \
        const double* y = PyArray_DATA(_y); \
        size_t n = PyArray_SIZE(_x); \
\
        for (size_t i=0; i<n; i++) { \
            if (isnan(x[i]) || isnan(y[i])) { \
                return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values"); \
            } \
            if (!(x[i] > 0.0) || !(y[i] > 0.0)) { \
                return PyErr_Format(PyExc_ValueError, "Expected arrays with strictly positive values (> 0)"); \
            } \
        } \
 \
        return PyFloat_FromDouble(NAME(x, y, n)); \
    }

PY_DISTANCE_ENTROPY_MEASURE(kullback_leibler)
PY_DISTANCE_ENTROPY_MEASURE(jeffreys)
PY_DISTANCE_ENTROPY_MEASURE(k_divergence)
PY_DISTANCE_ENTROPY_MEASURE(topsoe)
PY_DISTANCE_ENTROPY_MEASURE(jensen_shannon)
PY_DISTANCE_ENTROPY_MEASURE(jensen_difference)

#define PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(NAME) \
    static PyObject* py_pairwise_##NAME(PyObject* self, PyObject* args) {\
        if (PyTuple_Size(args) != 1)\
            return PyErr_Format(PyExc_TypeError, "Expected 1 argument");\
    \
        PyObject* args0 = PyTuple_GetItem(args, 0);\
        if (!args0) return NULL;\
    \
        if (!PyArray_Check(args0) || PyArray_NDIM((PyArrayObject*)args0) != 2)\
            return PyErr_Format(PyExc_TypeError, "Expected a 2D numpy array");\
    \
        const PyArrayObject* _D = (const PyArrayObject*)args0;\
        if (PyArray_TYPE(_D) != NPY_DOUBLE)\
            return PyErr_Format(PyExc_RuntimeError, "Expected a 2D numpy double-typed array");\
    \
        if (!PyArray_IS_C_CONTIGUOUS(_D))\
            return PyErr_Format(PyExc_RuntimeError, "Expected a 2D contiguous array");\
    \
        const double* D = PyArray_DATA(_D);\
        size_t n = PyArray_DIM(_D, 0);\
        size_t len = PyArray_DIM(_D, 1);\
        size_t total = n * len; \
        for (size_t i=0; i<total; i++) { \
            if (isnan(D[i])) { \
                return PyErr_Format(PyExc_ValueError, "Expected a 2D array with non-NA values"); \
            } \
            if (!(D[i] > 0.0)) { \
                return PyErr_Format(PyExc_ValueError, "Expected a 2D array with strictly positive values (> 0)"); \
            } \
        } \
    \
        npy_intp dims[2] = {n, n};\
        PyObject* py_dists = PyArray_SimpleNew(2, dims, NPY_DOUBLE);\
        if (!py_dists) return PyErr_NoMemory();\
        double* dist_matrix = PyArray_DATA((PyArrayObject*)py_dists);\
    \
        int i; \
        int j; \
        double result; \
    \
        Py_BEGIN_ALLOW_THREADS \
        \
        OMP_PARALLEL_PRAGMA \
        for (i=0; i<(int)n; i++) {\
            for (j=i; j<(int)n; j++) {\
                const double* x = D + (i * len);\
                const double* y = D + (j * len);\
                result = NAME(x, y, len);\
                dist_matrix[i * n + j] = result;\
                dist_matrix[j * n + i] = result;\
            }\
        }\
    \
        Py_END_ALLOW_THREADS\
    \
        return py_dists;\
    }

PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(kullback_leibler)
PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(jeffreys)
PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(k_divergence)
PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(topsoe)
PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(jensen_shannon)
PY_DISTANCE_PAIRWISE_ENTROPY_MEASURE(jensen_difference)

static PyObject* py_minkowski(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 3)
        return PyErr_Format(PyExc_TypeError, "Expected 3 arguments (array, array, p)");

    PyObject* args0 = PyTuple_GetItem(args, 0);
    PyObject* args1 = PyTuple_GetItem(args, 1);
    PyObject* args2 = PyTuple_GetItem(args, 2);
    if (!args0 || !args1 || !args2) return NULL;

    if (!PyArray_Check(args0) || !PyArray_Check(args1))
        return PyErr_Format(PyExc_RuntimeError, "Expected numpy arrays");

    const PyArrayObject* _x = (const PyArrayObject*)args0;
    const PyArrayObject* _y = (const PyArrayObject*)args1;
    if (PyArray_NDIM(_x) != 1 || PyArray_NDIM(_y) != 1)
        return PyErr_Format(PyExc_TypeError, "Expected 1D numpy arrays");

    if (PyArray_TYPE(_x) != NPY_DOUBLE || PyArray_TYPE(_y) != NPY_DOUBLE)
        return PyErr_Format(PyExc_RuntimeError, "Expected numpy double-typed arrays");

    if (!PyArray_IS_C_CONTIGUOUS(_x) || !PyArray_IS_C_CONTIGUOUS(_y))
        return PyErr_Format(PyExc_RuntimeError, "Expected contiguous arrays");

    if (PyArray_SIZE(_x) != PyArray_SIZE(_y))
        return PyErr_Format(PyExc_ValueError, "Expected same size arrays");

    if (!PyFloat_Check(args2) && !PyLong_Check(args2))
        return PyErr_Format(PyExc_TypeError, "Parameter 'p' must be a float or integer, got '%s'", Py_TYPE(args2)->tp_name);

    const double* x = PyArray_DATA(_x);
    const double* y = PyArray_DATA(_y);
    size_t n = PyArray_SIZE(_x);
    for (size_t i=0; i<n; i++) {
        if (isnan(x[i]) || isnan(y[i])) {
            return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values");
        }
    }

    double p = PyFloat_AsDouble(args2);
    if (PyErr_Occurred()) return NULL;
    if (p < 1.0)
        return PyErr_Format(PyExc_ValueError, "Parameter 'p' must be greater than or equal to 1");

    return PyFloat_FromDouble(minkowski(x, y, n, p)); 
}

static PyObject* py_pairwise_minkowski(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2)
        return PyErr_Format(PyExc_TypeError, "Expected 2 arguments");

    PyObject* args0 = PyTuple_GetItem(args, 0);
    PyObject* args1 = PyTuple_GetItem(args, 1);
    if (!args0 || !args1) return NULL;

    if (!PyArray_Check(args0) || PyArray_NDIM((PyArrayObject*)args0) != 2)
        return PyErr_Format(PyExc_TypeError, "Expected a 2D numpy array");

    const PyArrayObject* _D = (const PyArrayObject*)args0;
    if (PyArray_TYPE(_D) != NPY_DOUBLE)
        return PyErr_Format(PyExc_RuntimeError, "Expected a 2D numpy double-typed array");

    if (!PyArray_IS_C_CONTIGUOUS(_D))
        return PyErr_Format(PyExc_RuntimeError, "Expected a 2D contiguous array");

    if (!PyFloat_Check(args1) &&!PyLong_Check(args1))
        return PyErr_Format(PyExc_TypeError, "Parameter 'p' must be a float or integer, got '%s'", Py_TYPE(args1)->tp_name);

    const double* D = PyArray_DATA(_D);
    double p = PyFloat_AsDouble(args1);
    if (PyErr_Occurred()) return NULL;
    if (p < 1.0)
        return PyErr_Format(PyExc_ValueError, "Parameter 'p' must be greater than or equal to 1");
    size_t n = PyArray_DIM(_D, 0);
    size_t len = PyArray_DIM(_D, 1);
    size_t total = n * len;
    for (size_t i=0; i<total; i++) {
        if (isnan(D[i])) {
            return PyErr_Format(PyExc_ValueError, "Expected a 2D array with non-NA values");
        }
    }

    npy_intp dims[2] = {n, n};
    PyObject* py_dists = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!py_dists) return PyErr_NoMemory();
    double* dist_matrix = PyArray_DATA((PyArrayObject*)py_dists);

    int i;
    int j;
    double result;

    Py_BEGIN_ALLOW_THREADS

    #pragma omp parallel for schedule(dynamic) private(j, result)
    for (i=0; i<(int)n; i++) {
        for (j=i; j<(int)n; j++) {
            const double* x = D + (i * len);
            const double* y = D + (j * len);
            result = minkowski(x, y, len, p);
            dist_matrix[i * n + j] = result;
            dist_matrix[j * n + i] = result;
        }
    }

    Py_END_ALLOW_THREADS

    return py_dists;
}

static PyObject* py_acd(PyObject* self, PyObject* args) 
{
    PyObject *args0 = NULL;
    PyObject *args1 = NULL;
    PyObject *args2 = NULL;

    if (!PyArg_ParseTuple(args, "OO|O", &args0, &args1, &args2))
        return NULL;
    
    if (!PyArray_Check(args0) || !PyArray_Check(args1))
        return PyErr_Format(PyExc_RuntimeError, "Expected numpy arrays");

    const PyArrayObject* _x = (const PyArrayObject*)args0;
    const PyArrayObject* _y = (const PyArrayObject*)args1;
    if (PyArray_NDIM(_x) != 1 || PyArray_NDIM(_y) != 1)
        return PyErr_Format(PyExc_TypeError, "Expected 1D numpy arrays");

    if (PyArray_TYPE(_x) != NPY_DOUBLE || PyArray_TYPE(_y) != NPY_DOUBLE)
        return PyErr_Format(PyExc_RuntimeError, "Expected numpy double-typed arrays");

    if (!PyArray_IS_C_CONTIGUOUS(_x) || !PyArray_IS_C_CONTIGUOUS(_y))
        return PyErr_Format(PyExc_RuntimeError, "Expected contiguous arrays");

    if (PyArray_SIZE(_x) != PyArray_SIZE(_y))
        return PyErr_Format(PyExc_ValueError, "Expected same size arrays");
    
    const double* x = PyArray_DATA(_x);
    const double* y = PyArray_DATA(_y);
    size_t n = PyArray_SIZE(_x);
    for (size_t i=0; i<n; i++) {
        if (isnan(x[i])) {
            return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values");
        }
    }
    for (size_t j=0; j<n; j++) {
        if (isnan(y[j])) {
            return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values");
        }
    }

    size_t max_lag = 0;
    if (args2 == NULL || args2 == Py_None) {
        max_lag = (size_t)(10.0 * _log((double)n) / 2.30258509299404568402);
    } 
    else {
        if (!PyLong_Check(args2))
            return PyErr_Format(PyExc_TypeError, "Parameter 'max_lag' must be an integer, got '%s'", Py_TYPE(args2)->tp_name);
        max_lag = PyLong_AsSize_t(args2);
        if (max_lag == (size_t)-1 && PyErr_Occurred())
            return NULL;
    }

    size_t clamped_lag = n - 1;
    
    if (max_lag < 1)
        return PyErr_Format(PyExc_ValueError, "Parameter 'max_lag' must be greater than or equal to 1");

    else if (max_lag > clamped_lag) {
        if (n <= 1) 
            return PyErr_Format(PyExc_ValueError, "Array size must be greater than 1 to clamp 'max_lag'");
        char msg[256];
        snprintf(msg, sizeof(msg), "Parameter 'max_lag' (%zu) is greater than array size (%zu); clamping to %zu.", max_lag, n, clamped_lag);
        if (PyErr_WarnEx(PyExc_UserWarning, msg, 1) < 0) {
            return NULL;
        }
        max_lag = clamped_lag;
    }

    return PyFloat_FromDouble(acd(x, y, n, max_lag));
}

static PyObject* py_pairwise_acd(PyObject* self, PyObject* args) { 
    PyObject *args0 = NULL;
    PyObject *args1 = NULL;

    if (!PyArg_ParseTuple(args, "O|O", &args0, &args1))
        return NULL;

    if (!PyArray_Check(args0) || PyArray_NDIM((PyArrayObject*)args0) != 2)
        return PyErr_Format(PyExc_TypeError, "Expected a 2D numpy array");

    const PyArrayObject* _D = (const PyArrayObject*)args0;
    if (PyArray_TYPE(_D) != NPY_DOUBLE)
        return PyErr_Format(PyExc_RuntimeError, "Expected a 2D numpy double-typed array");

    if (!PyArray_IS_C_CONTIGUOUS(_D))
        return PyErr_Format(PyExc_RuntimeError, "Expected a 2D contiguous array");
        
    const double* D = PyArray_DATA(_D);
    size_t n = PyArray_DIM(_D, 0);
    size_t len = PyArray_DIM(_D, 1);
    size_t total = n * len;
    for (size_t i=0; i<total; i++) {
        if (isnan(D[i])) {
            return PyErr_Format(PyExc_ValueError, "Expected a 2D array with non-NA values");
        }
    }

    size_t max_lag = 0;
    if (args1 == NULL || args1 == Py_None) {
        max_lag = (size_t)(10.0 * _log((double)n) / 2.30258509299404568402);
    } 
    else {
        if (!PyLong_Check(args1))
            return PyErr_Format(PyExc_TypeError, "Parameter 'max_lag' must be an integer, got '%s'", Py_TYPE(args1)->tp_name);
        max_lag = PyLong_AsSize_t(args1);
        if (max_lag == (size_t)-1 && PyErr_Occurred())
            return NULL;
    }

    size_t clamped_lag = len - 1;
    
    if (max_lag < 1)
        return PyErr_Format(PyExc_ValueError, "Parameter 'max_lag' must be greater than or equal to 1");

    else if (max_lag > clamped_lag) {
        if (len <= 1) 
            return PyErr_Format(PyExc_ValueError, "Array size must be greater than 1 to clamp 'max_lag'");
        char msg[256];
        snprintf(msg, sizeof(msg), "Parameter 'max_lag' (%zu) is greater than array size (%zu); clamping to %zu.", max_lag, len, clamped_lag);
        if (PyErr_WarnEx(PyExc_UserWarning, msg, 1) < 0) {
            return NULL;
        }
        max_lag = clamped_lag;
    }

    npy_intp dims[2] = {n, n};
    PyObject* py_dists = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!py_dists) return PyErr_NoMemory();
    double* dist_matrix = PyArray_DATA((PyArrayObject*)py_dists);

    int i;
    int j;
    double result;

    Py_BEGIN_ALLOW_THREADS
    
    #pragma omp parallel for schedule(dynamic) private(j, result)
    for (i=0; i<(int)n; i++) {
        for (j=i; j<(int)n; j++) {
            const double* x = D + (i * len);
            const double* y = D + (j * len);
            result = acd(x, y, len, max_lag);
            dist_matrix[i * n + j] = result;
            dist_matrix[j * n + i] = result;
        }
    }

    Py_END_ALLOW_THREADS

    return py_dists;
}

static PyObject* py_md(PyObject* self, PyObject* args)
{
    if (PyTuple_Size(args) != 2)
        return PyErr_Format(PyExc_TypeError, "Expected 2 arguments");

    PyObject* args0 = PyTuple_GetItem(args, 0);
    PyObject* args1 = PyTuple_GetItem(args, 1);
    if (!args0 || !args1) return NULL;

    if (!PyArray_Check(args0) || !PyArray_Check(args1))
        return PyErr_Format(PyExc_RuntimeError, "Expected numpy arrays");

    const PyArrayObject* _x = (const PyArrayObject*)args0;
    const PyArrayObject* _y = (const PyArrayObject*)args1;

    if (PyArray_NDIM(_x) != 1 || PyArray_NDIM(_y) != 1)
        return PyErr_Format(PyExc_TypeError, "Expected 1D numpy arrays");

    if (PyArray_TYPE(_x) != NPY_DOUBLE || PyArray_TYPE(_y) != NPY_DOUBLE)
        return PyErr_Format(PyExc_RuntimeError, "Expected numpy double-typed arrays");

    if (!PyArray_IS_C_CONTIGUOUS(_x) || !PyArray_IS_C_CONTIGUOUS(_y))
        return PyErr_Format(PyExc_RuntimeError, "Expected contiguous arrays");

    const double* x = PyArray_DATA(_x);
    const double* y = PyArray_DATA(_y);
    size_t n_x = PyArray_SIZE(_x);
    size_t n_y = PyArray_SIZE(_y);
    for (size_t i=0; i<n_x; i++) {
        if (isnan(x[i])) {
            return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values");
        }
    }
    for (size_t j=0; j<n_y; j++) {
        if (isnan(y[j])) {
            return PyErr_Format(PyExc_ValueError, "Expected arrays with non-NA values");
        }
    }

    return PyFloat_FromDouble(md(x, y, n_x, n_y));
}

static PyObject* py_pairwise_md(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 1)
        return PyErr_Format(PyExc_TypeError, "Expected 1 argument");

    PyObject* args0 = PyTuple_GetItem(args, 0);
    if (!args0) return NULL;

    if (!PyArray_Check(args0) || PyArray_NDIM((PyArrayObject*)args0) != 2)
        return PyErr_Format(PyExc_TypeError, "Expected a 2D numpy array");

    const PyArrayObject* _D = (const PyArrayObject*)args0;
    if (PyArray_TYPE(_D) != NPY_DOUBLE)
        return PyErr_Format(PyExc_RuntimeError, "Expected a 2D numpy double-typed array");

    if (!PyArray_IS_C_CONTIGUOUS(_D))
        return PyErr_Format(PyExc_RuntimeError, "Expected a 2D contiguous array");

    const double* D = PyArray_DATA(_D);
    size_t n = PyArray_DIM(_D, 0);
    size_t len = PyArray_DIM(_D, 1);
    size_t total = n * len;
    for (size_t i=0; i<total; i++) {
        if (isnan(D[i])) {
            return PyErr_Format(PyExc_ValueError, "Expected a 2D array with non-NA values");
        }
    }

    npy_intp dims[2] = {n, n};
    PyObject* py_dists = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!py_dists) return PyErr_NoMemory();
    double* dist_matrix = PyArray_DATA((PyArrayObject*)py_dists);

    int i;
    int j;
    double result;
    
    Py_BEGIN_ALLOW_THREADS

    #pragma omp parallel for schedule(dynamic) private(j, result)
    for (i=0; i<(int)n; i++) {
        for (j=i; j<(int)n; j++) {
            const double* x = D + (i * len);
            const double* y = D + (j * len);
            result = md(x, y, len, len);
            dist_matrix[i * n + j] = result;
            dist_matrix[j * n + i] = result;
        }
    }

    Py_END_ALLOW_THREADS

    return py_dists;
}


// ============================================================================
// MODULE INITIALIZATION
// ============================================================================

static PyMethodDef lock_step_cmodule_methods[] = {
    {"euclidean", py_euclidean, METH_VARARGS, "Calculate Euclidean distance"},
    {"manhattan", py_manhattan, METH_VARARGS, "Calculate Manhattan distance"},
    {"minkowski", py_minkowski, METH_VARARGS, "Calculate Minkowski distance"},
    {"chebyshev", py_chebyshev, METH_VARARGS, "Calculate Chebyshev distance"},
    {"sorensen", py_sorensen, METH_VARARGS, "Calculate Sorensen distance"},
    {"gower", py_gower, METH_VARARGS, "Calculate Gower distance"},
    {"soergel", py_soergel, METH_VARARGS, "Calculate Soergel distance"},
    {"kulczynski", py_kulczynski, METH_VARARGS, "Calculate Kulczynski distance"},
    {"canberra", py_canberra, METH_VARARGS, "Calculate Canberra distance"},
    {"lorentzian", py_lorentzian, METH_VARARGS, "Calculate Lorentzian distance"},
    {"intersection", py_intersection, METH_VARARGS, "Calculate Intersection distance"},
    {"wave_hedges", py_wave_hedges, METH_VARARGS, "Calculate Wave Hedges distance"},
    {"czekanowski", py_czekanowski, METH_VARARGS, "Calculate Czekanowski distance"},
    {"motyka", py_motyka, METH_VARARGS, "Calculate Motyka distance"},
    {"tanimoto", py_tanimoto, METH_VARARGS, "Calculate Tanimoto distance"},
    {"inner_product", py_inner_product, METH_VARARGS, "Calculate Inner Product"},
    {"harmonic_mean", py_harmonic_mean, METH_VARARGS, "Calculate Harmonic Mean"},
    {"kumar_hassebrook", py_kumar_hassebrook, METH_VARARGS, "Calculate Kumar-Hassebrook distance"},
    {"jaccard", py_jaccard, METH_VARARGS, "Calculate Jaccard distance"},
    {"cosine", py_cosine, METH_VARARGS, "Calculate Cosine distance"},
    {"dice", py_dice, METH_VARARGS, "Calculate Dice distance"},
    {"fidelity", py_fidelity, METH_VARARGS, "Calculate Fidelity distance"},
    {"bhattacharyya", py_bhattacharyya, METH_VARARGS, "Calculate Bhattacharyya distance"},
    {"squared_chord", py_squared_chord, METH_VARARGS, "Calculate Squared-chord distance"},
    {"hellinger", py_hellinger, METH_VARARGS, "Calculate Hellinger distance"},
    {"matusita", py_matusita, METH_VARARGS, "Calculate Matusita distance"},
    {"squared_euclidean", py_squared_euclidean, METH_VARARGS, "Calculate Squared Euclidean distance"},
    {"clark", py_clark, METH_VARARGS, "Calculate Clark distance"},
    {"neyman_chisq", py_neyman_chisq, METH_VARARGS, "Calculate Neyman Chi-Square distance"},
    {"pearson_chisq", py_pearson_chisq, METH_VARARGS, "Calculate Pearson Chi-Square distance"},
    {"squared_chisq", py_squared_chisq, METH_VARARGS, "Calculate Squared Chi-Square distance"},
    {"divergence", py_divergence, METH_VARARGS, "Calculate Divergence distance"},
    {"additive_symmetric_chisq", py_additive_symmetric_chisq, METH_VARARGS, "Calculate Additive Symmmetric Chi-Square distance"},
    {"probabilistic_symmetric_chisq", py_probabilistic_symmetric_chisq, METH_VARARGS, "Calculate Probabilistic Symmetric Chi-Square distance"},
    {"kullback_leibler", py_kullback_leibler, METH_VARARGS, "Calculate Kullback-Leibler distance"},
    {"jeffreys", py_jeffreys, METH_VARARGS, "Calculate Jeffreys distance"},
    {"k_divergence", py_k_divergence, METH_VARARGS, "Calculate K Divergence"},
    {"topsoe", py_topsoe, METH_VARARGS, "Calculate Topsoe distance"},
    {"jensen_shannon", py_jensen_shannon, METH_VARARGS, "Calculate Jensen Shannon distance"},
    {"jensen_difference", py_jensen_difference, METH_VARARGS, "Calculate Jensen Difference distance"},
    {"vicis_wave_hedges", py_vicis_wave_hedges, METH_VARARGS, "Calculate Vicis-Wave Hedges distance"},
    {"emanon_2", py_emanon_2, METH_VARARGS, "Calculate Emanon 2 distance"},
    {"emanon_3", py_emanon_3, METH_VARARGS, "Calculate Emanon 3 distance"},
    {"emanon_4", py_emanon_4, METH_VARARGS, "Calculate Emanon 4 distance"},
    {"max_symmetric_chisq", py_max_symmetric_chisq, METH_VARARGS, "Calculate Max Symmetric Chi-Square distance"},
    {"min_symmetric_chisq", py_min_symmetric_chisq, METH_VARARGS, "Calculate Min-Symmetric Chi-Square distance"},
    {"taneja", py_taneja, METH_VARARGS, "Calculate Taneja distance"},
    {"kumar_johnson", py_kumar_johnson, METH_VARARGS, "Calculate Kumar-Johnson distance"},
    {"avg_l1_linf", py_avg_l1_linf, METH_VARARGS, "Calculate Avg (L1, Linf) distance"},
    {"dissim", py_dissim, METH_VARARGS, "Calculate DISSIM distance"},
    {"pcc", py_pcc, METH_VARARGS, "Calculate PCC distance"},
    {"acd", py_acd, METH_VARARGS, "Calculate ACD distance"},
    {"md", py_md, METH_VARARGS, "Calculate MD distance"},
    {"pairwise_euclidean", py_pairwise_euclidean, METH_VARARGS, "Calculate pairwise Euclidean distance"},
    {"pairwise_manhattan", py_pairwise_manhattan, METH_VARARGS, "Calculate pairwise Manhattan distance"},
    {"pairwise_minkowski", py_pairwise_minkowski, METH_VARARGS, "Calculate pairwise Minkowski distance"},
    {"pairwise_chebyshev", py_pairwise_chebyshev, METH_VARARGS, "Calculate pairwise Chebyshev distance"},
    {"pairwise_sorensen", py_pairwise_sorensen, METH_VARARGS, "Calculate pairwise Sorensen distance"},
    {"pairwise_gower", py_pairwise_gower, METH_VARARGS, "Calculate pairwise Gower distance"},
    {"pairwise_soergel", py_pairwise_soergel, METH_VARARGS, "Calculate pairwise Soergel distance"},
    {"pairwise_kulczynski", py_pairwise_kulczynski, METH_VARARGS, "Calculate pairwise Kulczynski distance"},
    {"pairwise_canberra", py_pairwise_canberra, METH_VARARGS, "Calculate pairwise Canberra distance"},
    {"pairwise_lorentzian", py_pairwise_lorentzian, METH_VARARGS, "Calculate pairwise Lorentzian distance"},
    {"pairwise_intersection", py_pairwise_intersection, METH_VARARGS, "Calculate pairwise Intersection distance"},
    {"pairwise_wave_hedges", py_pairwise_wave_hedges, METH_VARARGS, "Calculate pairwise Wave Hedges distance"},
    {"pairwise_czekanowski", py_pairwise_czekanowski, METH_VARARGS, "Calculate pairwise Czekanowski distance"},
    {"pairwise_motyka", py_pairwise_motyka, METH_VARARGS, "Calculate pairwise Motyka distance"},
    {"pairwise_tanimoto", py_pairwise_tanimoto, METH_VARARGS, "Calculate pairwise Tanimoto distance"},
    {"pairwise_inner_product", py_pairwise_inner_product, METH_VARARGS, "Calculate pairwise Inner Product"},
    {"pairwise_harmonic_mean", py_pairwise_harmonic_mean, METH_VARARGS, "Calculate pairwise Harmonic Mean"},
    {"pairwise_kumar_hassebrook", py_pairwise_kumar_hassebrook, METH_VARARGS, "Calculate pairwise Kumar-Hassebrook distance"},
    {"pairwise_jaccard", py_pairwise_jaccard, METH_VARARGS, "Calculate pairwise Jaccard distance"},
    {"pairwise_cosine", py_pairwise_cosine, METH_VARARGS, "Calculate pairwise Cosine distance"},
    {"pairwise_dice", py_pairwise_dice, METH_VARARGS, "Calculate pairwise Dice distance"},
    {"pairwise_fidelity", py_pairwise_fidelity, METH_VARARGS, "Calculate pairwise Fidelity distance"},
    {"pairwise_bhattacharyya", py_pairwise_bhattacharyya, METH_VARARGS, "Calculate pairwise Bhattacharyya distance"},
    {"pairwise_squared_chord", py_pairwise_squared_chord, METH_VARARGS, "Calculate pairwise Squared-chord distance"},
    {"pairwise_hellinger", py_pairwise_hellinger, METH_VARARGS, "Calculate pairwise Hellinger distance"},
    {"pairwise_matusita", py_pairwise_matusita, METH_VARARGS, "Calculate pairwise Matusita distance"},
    {"pairwise_squared_euclidean", py_pairwise_squared_euclidean, METH_VARARGS, "Calculate pairwise Squared Euclidean distance"},
    {"pairwise_clark", py_pairwise_clark, METH_VARARGS, "Calculate pairwise Clark distance"},
    {"pairwise_neyman_chisq", py_pairwise_neyman_chisq, METH_VARARGS, "Calculate pairwise Neyman Chi-Square distance"},
    {"pairwise_pearson_chisq", py_pairwise_pearson_chisq, METH_VARARGS, "Calculate pairwise Pearson Chi-Square distance"},
    {"pairwise_squared_chisq", py_pairwise_squared_chisq, METH_VARARGS, "Calculate pairwise Squared Chi-Square distance"},
    {"pairwise_divergence", py_pairwise_divergence, METH_VARARGS, "Calculate pairwise Divergence distance"},
    {"pairwise_additive_symmetric_chisq", py_pairwise_additive_symmetric_chisq, METH_VARARGS, "Calculate pairwise Additive Symmmetric Chi-Square distance"},
    {"pairwise_probabilistic_symmetric_chisq", py_pairwise_probabilistic_symmetric_chisq, METH_VARARGS, "Calculate pairwise Probabilistic Symmetric Chi-Square distance"},
    {"pairwise_kullback_leibler", py_pairwise_kullback_leibler, METH_VARARGS, "Calculate pairwise Kullback-Leibler distance"},
    {"pairwise_jeffreys", py_pairwise_jeffreys, METH_VARARGS, "Calculate pairwise Jeffreys distance"},
    {"pairwise_k_divergence", py_pairwise_k_divergence, METH_VARARGS, "Calculate pairwise K Divergence"},
    {"pairwise_topsoe", py_pairwise_topsoe, METH_VARARGS, "Calculate pairwise Topsoe distance"},
    {"pairwise_jensen_shannon", py_pairwise_jensen_shannon, METH_VARARGS, "Calculate pairwise Jensen Shannon distance"},
    {"pairwise_jensen_difference", py_pairwise_jensen_difference, METH_VARARGS, "Calculate pairwise Jensen Difference distance"},
    {"pairwise_vicis_wave_hedges", py_pairwise_vicis_wave_hedges, METH_VARARGS, "Calculate pairwise Vicis-Wave Hedges distance"},
    {"pairwise_emanon_2", py_pairwise_emanon_2, METH_VARARGS, "Calculate pairwise Emanon 2 distance"},
    {"pairwise_emanon_3", py_pairwise_emanon_3, METH_VARARGS, "Calculate pairwise Emanon 3 distance"},
    {"pairwise_emanon_4", py_pairwise_emanon_4, METH_VARARGS, "Calculate pairwise Emanon 4 distance"},
    {"pairwise_max_symmetric_chisq", py_pairwise_max_symmetric_chisq, METH_VARARGS, "Calculate pairwise Max Symmetric Chi-Square distance"},
    {"pairwise_min_symmetric_chisq", py_pairwise_min_symmetric_chisq, METH_VARARGS, "Calculate pairwise Min-Symmetric Chi-Square distance"},
    {"pairwise_taneja", py_pairwise_taneja, METH_VARARGS, "Calculate pairwise Taneja distance"},
    {"pairwise_kumar_johnson", py_pairwise_kumar_johnson, METH_VARARGS, "Calculate pairwise Kumar-Johnson distance"},
    {"pairwise_avg_l1_linf", py_pairwise_avg_l1_linf, METH_VARARGS, "Calculate pairwise Avg (L1, Linf) distance"},
    {"pairwise_dissim", py_pairwise_dissim, METH_VARARGS, "Calculate pairwise DISSIM distance"},
    {"pairwise_pcc", py_pairwise_pcc, METH_VARARGS, "Calculate pairwise PCC distance"},
    {"pairwise_acd", py_pairwise_acd, METH_VARARGS, "Calculate pairwise ACD distance"},
    {"pairwise_md", py_pairwise_md, METH_VARARGS, "Calculate pairwise MD distance"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef lock_step_cmodule_module = {
    PyModuleDef_HEAD_INIT,
    "_lock_step_cmodule", 
    "Lock-Step Time-Series Distance Measures including "
    "Minkowski-based measures, L1 Functions, Intersection Functions, "
    "Inner Product Functions, Squared Chord Functions, Squared L2 Functions, "
    "Shannon's Entropy Functions, Vicissitude Functions, Combination Functions, Other Functions.",
    -1,
    lock_step_cmodule_methods
};

PyMODINIT_FUNC PyInit__lock_step() {
    PyObject* mod = PyModule_Create(&lock_step_cmodule_module);
    if (!mod) return NULL;
    import_array(); 
    return mod;
}





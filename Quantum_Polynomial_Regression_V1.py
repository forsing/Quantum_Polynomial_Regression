# Quantum_Polynomial_Regression 
# Čebiševljevi polinomi 




# ======================================================================
# Quantum_Polynomial_Regression_V1.py
# ======================================================================
#
# Quantum Polynomial Regression V1
#
# Quantum Signal Processing
# Chebyshev Polynomial Transformation
# Trainable Quantum Phase Angles
# Controlled Quantum Interference
# Exact Polynomial Moments
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez Ridge i L-BFGS-B.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import re

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from numpy.polynomial import chebyshev as cheb
from numpy.polynomial import polynomial as poly

from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL = math.comb(N, K)

DEGREES = (2, 3, 4)

MAX_DEGREE = max(DEGREES)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

VISIBILITY = 0.94

MAX_OPT_ITER = 55

MAP_BLOCK = 128

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# PARAMETRI ISTORIJSKOG SIGNALA
# ======================================================================

@dataclass(frozen=True)
class SignalParameters:

    fast: float
    medium: float
    slow: float
    scale: float


SIGNAL_PARAMETERS = (

    SignalParameters(
        fast=0.35,
        medium=0.10,
        slow=0.020,
        scale=4.0
    ),

    SignalParameters(
        fast=0.20,
        medium=0.06,
        slow=0.012,
        scale=5.0
    ),

    SignalParameters(
        fast=0.12,
        medium=0.035,
        slow=0.006,
        scale=6.0
    ),

)


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    numbers = tuple(
        sorted(int(x) for x in numbers)
    )

    if not numbers:
        return 0

    result = 1
    current = 1

    for a, b in zip(
        numbers,
        numbers[1:]
    ):

        if b == a + 1:
            current += 1
        else:
            current = 1

        result = max(
            result,
            current
        )

    return result


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenih granica."
    )

    return value


# ======================================================================
# UCITAVANJE CSV BEZ HEDERA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(draws, n):

    result = np.zeros(
        (len(draws), n),
        dtype=np.float64
    )

    result[
        np.arange(len(draws))[:, None],
        draws
    ] = 1.0

    require(
        np.all(
            result.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna matrica istorijskih kombinacija."
    )

    return result


# ======================================================================
# HRONOLOSKI SIGNAL
# ======================================================================
#
# Tri vremenske skale opisuju promene stanja.
#
# fast   = kratkorocna dinamika
# medium = srednjorocna dinamika
# slow   = dugorocna dinamika
#
# Koriste se razlike izmedju skala, promena
# poslednjeg kola i dinamika ponavljanja.
#
# Signal za kolo t formira se pre nego sto
# rezultat kola t udje u memoriju.
#
# ======================================================================

def historical_signals(
    incidence,
    parameters
):

    count, n = incidence.shape

    fast = np.zeros(n)
    medium = np.zeros(n)
    slow = np.zeros(n)

    previous = np.zeros(n)

    transition_memory = np.zeros(n)

    result = np.zeros(
        (count + 1, n),
        dtype=np.float64
    )

    for t in range(count):

        current = incidence[t]

        change = (
            current - previous
        )

        transition_memory = (
            (1.0 - parameters.medium)
            * transition_memory
            + parameters.medium * change
        )

        fast = (
            (1.0 - parameters.fast)
            * fast
            + parameters.fast * current
        )

        medium = (
            (1.0 - parameters.medium)
            * medium
            + parameters.medium * current
        )

        slow = (
            (1.0 - parameters.slow)
            * slow
            + parameters.slow * current
        )

        short_contrast = (
            fast - medium
        )

        long_contrast = (
            medium - slow
        )

        signal = (
            short_contrast
            + long_contrast
            + transition_memory
            + short_contrast * long_contrast
        )

        # Centriranje ne koristi buduca kola.

        signal = (
            signal - signal.mean()
        )

        signal = np.tanh(
            parameters.scale * signal
        )

        result[t + 1] = signal

        previous = current.copy()

    require(
        np.all(np.isfinite(result)),
        "Istorijski signal sadrzi NaN ili Inf."
    )

    require(
        np.max(np.abs(result)) <= 1.0 + TOL,
        "Signal je izvan QSP intervala."
    )

    return result


# ======================================================================
# QISKIT QUANTUM SIGNAL PROCESSING
# ======================================================================
#
# Signal x pripada intervalu [-1,1].
#
# W(x) = RY(2 arccos(x))
#
# Matrica signala:
#
#        [ x          -sqrt(1-x^2) ]
# W(x) = [                         ]
#        [ sqrt(1-x^2)       x      ]
#
# QSP sekvenca koristi W(x) i promenljive RZ faze.
#
# Za nulte faze:
#
# <0| W(x)^d |0> = T_d(x)
#
# T_d je Cebisevljev polinom stepena d.
#
# Pomocni kubit omogucava interferometrijsko
# merenje realnog dela kvantne amplitude.
#
# ======================================================================

def qsp_circuit(
    x,
    phases,
    visibility=VISIBILITY
):

    x = float(x)

    require(
        -1.0 - TOL <= x <= 1.0 + TOL,
        "QSP signal je izvan intervala."
    )

    x = float(
        np.clip(
            x,
            -1.0,
            1.0
        )
    )

    phases = np.asarray(
        phases,
        dtype=np.float64
    )

    degree = len(phases) - 1

    require(
        degree >= 1,
        "QSP zahteva najmanje jedan signal."
    )

    require(
        0.0 < visibility <= 1.0,
        "Neispravna vidljivost interferencije."
    )

    theta = (
        2.0 * math.acos(x)
    )

    # q0 = pomocni interferometrijski kubit
    # q1 = signalni kubit

    circuit = QuantumCircuit(2)

    circuit.ry(
        math.asin(visibility),
        0
    )

    circuit.crz(
        float(phases[0]),
        0,
        1
    )

    for layer in range(degree):

        circuit.cry(
            theta,
            0,
            1
        )

        circuit.crz(
            float(phases[layer + 1]),
            0,
            1
        )

    circuit.h(0)

    return circuit


def qsp_probability(
    x,
    phases,
    visibility=VISIBILITY
):

    circuit = qsp_circuit(
        x,
        phases,
        visibility
    )

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128
    )

    norm = float(
        np.vdot(
            amplitudes,
            amplitudes
        ).real
    )

    require(
        abs(norm - 1.0) < TOL,
        "QSP stanje nije normalizovano."
    )

    # Qiskit little-endian.
    # q0 = 0 odgovara indeksima 0 i 2.

    probability = float(
        abs(amplitudes[0]) ** 2
        +
        abs(amplitudes[2]) ** 2
    )

    require(
        -TOL <= probability <= 1.0 + TOL,
        "Neispravna QSP verovatnoca."
    )

    return probability


# ======================================================================
# DVE QSP SEKQUENCE
# ======================================================================
#
# Standardni QSP ima ogranicenje parnosti.
#
# Kombinujemo sekvence stepena d i d-1.
#
# Na taj nacin model moze imati i parne
# i neparne polinomske doprinose.
#
# Obe sekvence koriste stvarna Qiskit kola.
#
# ======================================================================

def quantum_mass(
    x,
    phases
):

    phases = np.asarray(
        phases,
        dtype=np.float64
    )

    require(
        len(phases) >= 3,
        "Potrebne su najmanje tri QSP faze."
    )

    first = qsp_probability(
        x,
        phases
    )

    second = qsp_probability(
        x,
        phases[:-1]
    )

    result = (
        0.5 * first
        + 0.5 * second
    )

    lower = (
        1.0 - VISIBILITY
    ) / 2.0

    upper = (
        1.0 + VISIBILITY
    ) / 2.0

    require(
        lower - TOL <= result <= upper + TOL,
        "QSP masa je izvan teorijskih granica."
    )

    return result


# ======================================================================
# CEBISEVLJEVI CVOROVI
# ======================================================================
#
# QSP masa je polinom ogranicenog stepena.
#
# Dovoljno je d+1 razlicitih tacaka za
# njegovu potpunu rekonstrukciju.
#
# Qiskit izracunava amplitudu u svakom cvoru.
#
# Interpolacija je numericko ubrzanje izvrsavanja
# istog kvantnog polinoma.
#
# Nema dodatnog naucenog regresionog sloja.
#
# ======================================================================

@lru_cache(maxsize=None)
def interpolation_data(degree):

    degree = int(degree)

    require(
        degree >= 1,
        "Neispravan stepen interpolacije."
    )

    count = degree + 1

    angles = (
        math.pi
        * (
            np.arange(count, dtype=np.float64)
            + 0.5
        )
        / count
    )

    nodes = np.cos(
        angles
    )

    vandermonde = cheb.chebvander(
        nodes,
        degree
    )

    inverse = np.linalg.inv(
        vandermonde
    )

    nodes.setflags(
        write=False
    )

    inverse.setflags(
        write=False
    )

    return (
        nodes,
        inverse
    )


def qsp_coefficients(phases):

    phases = np.asarray(
        phases,
        dtype=np.float64
    )

    degree = len(phases) - 1

    nodes, inverse = interpolation_data(
        degree
    )

    masses = np.asarray(
        [
            quantum_mass(
                float(x),
                phases
            )
            for x in nodes
        ],
        dtype=np.float64
    )

    coefficients = (
        inverse @ masses
    )

    require(
        np.all(np.isfinite(coefficients)),
        "QSP koeficijenti nisu konacni."
    )

    return coefficients


def power_coefficients(
    chebyshev_coefficients
):

    result = cheb.cheb2poly(
        chebyshev_coefficients
    )

    required_length = len(
        chebyshev_coefficients
    )

    if len(result) < required_length:

        result = np.pad(
            result,
            (
                0,
                required_length - len(result)
            )
        )

    return np.asarray(
        result,
        dtype=np.float64
    )


# ======================================================================
# TACNI POLINOMSKI MOMENTI
# ======================================================================
#
# Za kombinaciju S:
#
# x(S) = (1/K) sum_{i in S} signal_i
#
# QSP masa:
#
# g(x) = c0 + c1*x + ... + cd*x^d
#
# Normalizacija:
#
# Z = sum_S g(x(S))
#
# Racunamo sve momente zbirnog signala preko
# dinamickog programiranja.
#
# D[j,r] =
#
# sum_{|S|=j} (sum_{i in S} signal_i / K)^r
#
# Pri dodavanju novog broja koristimo
# binomnu teoremu.
#
# ======================================================================

def exact_raw_moments(
    signals,
    k,
    degree
):

    signals = np.asarray(
        signals,
        dtype=np.float64
    )

    require(
        signals.ndim == 2,
        "Signali moraju biti dvodimenzionalni."
    )

    count, n = signals.shape

    require(
        1 <= k <= n,
        "Neispravna kardinalnost momenata."
    )

    require(
        np.max(np.abs(signals)) <= 1.0 + TOL,
        "Signal izvan domena momenata."
    )

    table = np.zeros(
        (k + 1, degree + 1, count),
        dtype=np.float64
    )

    table[0, 0] = 1.0

    for index in range(n):

        value = (
            signals[:, index] / k
        )

        powers = [
            np.ones(
                count,
                dtype=np.float64
            )
        ]

        for exponent in range(1, degree + 1):

            powers.append(
                powers[-1] * value
            )

        maximum = min(
            k,
            index + 1
        )

        # Opadajuci redosled kardinalnosti
        # sprecava ponovni izbor istog broja.

        for selected in range(
            maximum,
            0,
            -1
        ):

            previous = table[
                selected - 1
            ]

            current = table[
                selected
            ]

            for order in range(
                degree + 1
            ):

                addition = np.zeros(
                    count,
                    dtype=np.float64
                )

                for suborder in range(
                    order + 1
                ):

                    addition += (
                        math.comb(
                            order,
                            suborder
                        )
                        * previous[suborder]
                        * powers[order - suborder]
                    )

                current[order] += addition

    result = table[k].T.copy()

    total = math.comb(
        n,
        k
    )

    require(
        np.allclose(
            result[:, 0],
            total,
            atol=1.0e-7,
            rtol=0.0
        ),
        "Nulti momenat nije jednak broju kombinacija."
    )

    require(
        np.all(np.isfinite(result)),
        "Polinomski momenti sadrze NaN ili Inf."
    )

    return result


# ======================================================================
# PRIPREMA ISTORIJSKOG SKUPA
# ======================================================================

@dataclass
class PolynomialDataset:

    signals: np.ndarray

    moments: np.ndarray

    observed_x: np.ndarray

    observed_powers: np.ndarray

    total: int


def prepare_dataset(
    draws,
    incidence,
    signal_parameters
):

    signals = historical_signals(
        incidence,
        signal_parameters
    )

    count = len(draws)

    require(
        len(signals) == count + 1,
        "Nepotpuna istorija signala."
    )

    # Signali t koriste samo podatke pre t.

    observed_x = np.mean(
        signals[
            np.arange(count)[:, None],
            draws
        ],
        axis=1
    )

    observed_powers = poly.polyvander(
        observed_x,
        MAX_DEGREE
    )

    moments = exact_raw_moments(
        signals,
        K,
        MAX_DEGREE
    )

    return PolynomialDataset(
        signals=signals,
        moments=moments,
        observed_x=observed_x,
        observed_powers=observed_powers,
        total=math.comb(
            incidence.shape[1],
            K
        )
    )


# ======================================================================
# QUANTUM NEGATIVE LOG LIKELIHOOD
# ======================================================================
#
# P(S_t | H_t) =
#
# g_theta(x(S_t)) / Z_theta(H_t)
#
# Parametri theta su iskljucivo faze QSP kola.
#
# ======================================================================

def interval_nll(
    dataset,
    coefficients,
    start,
    stop
):

    coefficients = np.asarray(
        coefficients,
        dtype=np.float64
    )

    width = len(coefficients)

    require(
        0 <= start < stop <= len(dataset.observed_x),
        "Neispravan NLL interval."
    )

    observed = (
        dataset.observed_powers[
            start:stop,
            :width
        ]
        @ coefficients
    )

    partition = (
        dataset.moments[
            start:stop,
            :width
        ]
        @ coefficients
    )

    require(
        np.all(np.isfinite(observed)),
        "Neispravne posmatrane QSP mase."
    )

    require(
        np.all(np.isfinite(partition)),
        "Neispravne QSP normalizacije."
    )

    require(
        np.all(observed > 0.0),
        "Nepozitivna masa istorijskog ishoda."
    )

    require(
        np.all(partition > 0.0),
        "Nepozitivna normalizacija."
    )

    require(
        np.all(observed <= partition + TOL),
        "Masa ishoda je veca od normalizacije."
    )

    losses = (
        np.log(partition)
        - np.log(observed)
    )

    return float(
        losses.mean()
    )


# ======================================================================
# PARAMETER-SHIFT QSP GRADIJENT
# ======================================================================
#
# Zbog interferometrijskog merenja realnog
# dela amplitude, svaka faza pojedinacno ulazi
# kao sin(phi/2) i cos(phi/2).
#
# Za takvu zavisnost:
#
# df/dphi =
#
# [f(phi+pi) - f(phi-pi)] / 4
#
# Gradijent se izracunava direktno iz
# pomerenih Qiskit kola.
#
# ======================================================================

def qsp_parameter_shift(phases):

    phases = np.asarray(
        phases,
        dtype=np.float64
    )

    width = len(phases)

    derivative = np.zeros(
        (width, width),
        dtype=np.float64
    )

    for index in range(width):

        plus = phases.copy()
        minus = phases.copy()

        plus[index] += math.pi
        minus[index] -= math.pi

        plus_coefficients = power_coefficients(
            qsp_coefficients(plus)
        )

        minus_coefficients = power_coefficients(
            qsp_coefficients(minus)
        )

        derivative[index] = (
            plus_coefficients
            - minus_coefficients
        ) / 4.0

    return derivative


# ======================================================================
# OPTIMIZACIJA KVANTNIH FAZA
# ======================================================================

@dataclass
class QuantumFit:

    degree: int

    phases: np.ndarray

    chebyshev: np.ndarray

    coefficients: np.ndarray

    train_nll: float

    iterations: int

    converged: bool


def initial_phases(degree):

    positions = np.arange(
        degree + 1,
        dtype=np.float64
    )

    return (
        0.31
        + 0.57 * positions
        + 0.19 * np.cos(
            positions + 1.0
        )
    )


class QuantumObjective:

    def __init__(
        self,
        dataset,
        degree,
        start,
        stop
    ):

        self.dataset = dataset
        self.degree = degree
        self.start = start
        self.stop = stop

        self.width = degree + 1

        self.observed = (
            dataset.observed_powers[
                start:stop,
                :self.width
            ]
        )

        self.moments = (
            dataset.moments[
                start:stop,
                :self.width
            ]
        )

        self.best_loss = math.inf

        self.best_phases = None

        self.evaluations = 0

    def evaluate(self, phases):

        phases = np.asarray(
            phases,
            dtype=np.float64
        )

        quantum_coeff = qsp_coefficients(
            phases
        )

        coefficients = power_coefficients(
            quantum_coeff
        )

        observed_mass = (
            self.observed @ coefficients
        )

        partition = (
            self.moments @ coefficients
        )

        require(
            np.all(observed_mass > 0.0),
            "Optimizacija je dobila nepozitivnu masu."
        )

        require(
            np.all(partition > 0.0),
            "Optimizacija je dobila nepozitivno Z."
        )

        loss = float(
            np.mean(
                np.log(partition)
                - np.log(observed_mass)
            )
        )

        # Gradijent NLL prema polinomskim
        # koeficijentima kvantnog kola.

        derivative_coefficients = np.mean(
            self.moments
            / partition[:, None]
            -
            self.observed
            / observed_mass[:, None],
            axis=0
        )

        # Qiskit parameter-shift gradijent
        # prema stvarnim kvantnim fazama.

        shift = qsp_parameter_shift(
            phases
        )

        gradient = (
            shift
            @ derivative_coefficients
        )

        require(
            math.isfinite(loss),
            "NLL optimizacije nije konacan."
        )

        require(
            np.all(np.isfinite(gradient)),
            "QSP gradijent nije konacan."
        )

        if loss < self.best_loss:

            self.best_loss = loss

            self.best_phases = phases.copy()

        self.evaluations += 1

        return (
            loss,
            gradient
        )


def fit_quantum_model(
    dataset,
    degree,
    stop,
    starting_phases=None
):

    require(
        degree in DEGREES,
        "Nepodrzan stepen QSP."
    )

    require(
        2 <= stop <= len(dataset.observed_x),
        "Neispravna granica ucenja."
    )

    if starting_phases is None:

        start = initial_phases(
            degree
        )

    else:

        start = np.asarray(
            starting_phases,
            dtype=np.float64
        ).copy()

    require(
        len(start) == degree + 1,
        "Pogresan broj pocetnih faza."
    )

    objective = QuantumObjective(
        dataset=dataset,
        degree=degree,
        start=1,
        stop=stop
    )

    # Klasicni optimizator podesava samo
    # faze kvantnog kola.

    optimization = minimize(
        fun=objective.evaluate,
        x0=start,
        method="BFGS",
        jac=True,
        options={
            "maxiter": MAX_OPT_ITER,
            "gtol": 1.0e-7,
            "disp": False,
        }
    )

    require(
        objective.best_phases is not None,
        "Kvantni model nije pronasao parametre."
    )

    phases = (
        objective.best_phases.copy()
    )

    quantum_coeff = qsp_coefficients(
        phases
    )

    coefficients = power_coefficients(
        quantum_coeff
    )

    train_nll = interval_nll(
        dataset,
        coefficients,
        1,
        stop
    )

    require(
        abs(
            train_nll
            - objective.best_loss
        ) < 1.0e-8,
        "NLL naucenog kvantnog modela nije dosledan."
    )

    return QuantumFit(
        degree=degree,
        phases=phases,
        chebyshev=quantum_coeff,
        coefficients=coefficients,
        train_nll=train_nll,
        iterations=int(optimization.nit),
        converged=bool(optimization.success)
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
# ======================================================================

@dataclass
class Selection:

    signal_parameters: SignalParameters

    degree: int

    validation_nll: float

    fit: QuantumFit


def select_quantum_model(
    draws,
    incidence,
    train_end,
    valid_end
):

    best = None

    # Do kraja validacije se ne koriste
    # test podaci.

    for parameters in SIGNAL_PARAMETERS:

        dataset = prepare_dataset(
            draws[:valid_end],
            incidence[:valid_end],
            parameters
        )

        for degree in DEGREES:

            fit = fit_quantum_model(
                dataset=dataset,
                degree=degree,
                stop=train_end
            )

            validation_nll = interval_nll(
                dataset,
                fit.coefficients,
                train_end,
                valid_end
            )

            if DETAILS:

                print(
                    "QSP",
                    degree,
                    parameters,
                    f"TRAIN {fit.train_nll:.8f}",
                    f"VALID {validation_nll:.8f}",
                    f"ITER {fit.iterations}"
                )

            if (
                best is None
                or validation_nll < best.validation_nll
            ):

                best = Selection(
                    signal_parameters=parameters,
                    degree=degree,
                    validation_nll=validation_nll,
                    fit=fit
                )

    require(
        best is not None,
        "Izbor kvantnog modela nije uspeo."
    )

    return best


# ======================================================================
# NEXT NORMALIZACIJA
# ======================================================================

def next_partition(
    dataset,
    fit
):

    width = len(
        fit.coefficients
    )

    result = float(
        dataset.moments[-1, :width]
        @ fit.coefficients
    )

    lower = (
        1.0 - VISIBILITY
    ) / 2.0

    upper = (
        1.0 + VISIBILITY
    ) / 2.0

    require(
        math.isfinite(result)
        and result > 0.0,
        "NEXT normalizacija nije pozitivna."
    )

    require(
        result >= dataset.total * lower - 1.0e-6,
        "NEXT normalizacija ispod teorijske granice."
    )

    require(
        result <= dataset.total * upper + 1.0e-6,
        "NEXT normalizacija iznad teorijske granice."
    )

    return result


# ======================================================================
# EXACT GLOBAL MAP
# ======================================================================
#
# Za sortiranu sedmorku:
#
# S = (a,b,c,d,p,e,f)
#
# p je peti broj kombinacije.
#
# a < b < c < d < p < e < f
#
# Svaka sedmorka se pojavljuje tacno jednom.
#
# QSP signal:
#
# x(S) = (x_a + x_b + ... + x_f) / 7
#
# Zatim se izracunava QSP polinom cele sedmorke.
#
# ======================================================================

def combination_array(
    start,
    stop,
    size
):

    count = stop - start

    if count < size:

        return np.empty(
            (0, size),
            dtype=np.int16
        )

    result = np.asarray(
        list(
            combinations(
                range(start, stop),
                size
            )
        ),
        dtype=np.int16
    )

    require(
        len(result) == math.comb(count, size),
        "Neispravan broj parcijalnih kombinacija."
    )

    return result


def left_pivot_runs(
    groups,
    pivot
):

    result = np.ones(
        len(groups),
        dtype=np.int16
    )

    active = np.ones(
        len(groups),
        dtype=bool
    )

    for distance in range(1, 5):

        active &= (
            groups[:, -distance]
            == pivot - distance
        )

        result += active.astype(
            np.int16
        )

    return result


def right_pivot_runs(
    groups,
    pivot
):

    result = np.zeros(
        len(groups),
        dtype=np.int16
    )

    active = np.ones(
        len(groups),
        dtype=bool
    )

    for distance in range(1, 3):

        active &= (
            groups[:, distance - 1]
            == pivot + distance
        )

        result += active.astype(
            np.int16
        )

    return result


@dataclass
class MAPResult:

    indices: tuple

    mass: float
    probability: float

    signal: float

    visited: int
    allowed: int

    direct_partition: float


def exact_global_map(
    signal,
    fit,
    partition,
    max_run=MAX_RUN,
    block_size=MAP_BLOCK
):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    n = len(signal)

    require(
        n >= 7,
        "Nedovoljna dimenzija za MAP."
    )

    require(
        max_run >= 4,
        "Ovaj MAP dekoder podrzava MAX_RUN >= 4."
    )

    require(
        block_size > 0,
        "Neispravna velicina bloka."
    )

    require(
        np.all(np.isfinite(signal)),
        "MAP signal nije konacan."
    )

    best_mass = -math.inf
    best_indices = None

    visited = 0
    allowed = 0

    partial_sums = []

    for pivot in range(
        4,
        n - 2
    ):

        left = combination_array(
            0,
            pivot,
            4
        )

        right = combination_array(
            pivot + 1,
            n,
            2
        )

        if len(left) == 0 or len(right) == 0:
            continue

        visited += (
            len(left) * len(right)
        )

        left_sum = (
            signal[left].sum(axis=1)
            + signal[pivot]
        )

        right_sum = (
            signal[right].sum(axis=1)
        )

        left_runs = left_pivot_runs(
            left,
            pivot
        )

        right_runs = right_pivot_runs(
            right,
            pivot
        )

        # Blokovi ogranicavaju potrosnju RAM-a.

        for start in range(
            0,
            len(left),
            block_size
        ):

            end = min(
                start + block_size,
                len(left)
            )

            combined_signal = (
                left_sum[start:end, None]
                + right_sum[None, :]
            ) / 7.0

            masses = cheb.chebval(
                combined_signal,
                fit.chebyshev
            )

            require(
                np.all(np.isfinite(masses)),
                "MAP mase nisu konacne."
            )

            require(
                np.all(masses > 0.0),
                "MAP sadrzi nepozitivne mase."
            )

            # Nezavisna direktna normalizacija
            # svih sedmorki pre NEXT ogranicenja.

            partial_sums.append(
                float(
                    masses.sum(
                        dtype=np.float64
                    )
                )
            )

            # Svaki niz sa najmanje pet brojeva
            # mora obuhvatiti pivot.

            forbidden = (
                left_runs[start:end, None]
                + right_runs[None, :]
                > max_run
            )

            allowed += (
                masses.size
                - int(np.count_nonzero(forbidden))
            )

            masses[forbidden] = -np.inf

            flat = int(
                np.argmax(masses)
            )

            i, j = np.unravel_index(
                flat,
                masses.shape
            )

            mass = float(
                masses[i, j]
            )

            if not math.isfinite(mass):
                continue

            indices = (
                tuple(
                    int(x)
                    for x in left[start + i]
                )
                + (pivot,)
                + tuple(
                    int(x)
                    for x in right[j]
                )
            )

            if (
                mass > best_mass
                or
                (
                    mass == best_mass
                    and
                    (
                        best_indices is None
                        or indices < best_indices
                    )
                )
            ):

                best_mass = mass
                best_indices = indices

    require(
        visited == math.comb(n, 7),
        "Globalna pretraga nije obuhvatila sve sedmorke."
    )

    require(
        best_indices is not None,
        "Globalni maksimum nije pronadjen."
    )

    require(
        longest_run(best_indices) <= max_run,
        "Globalni maksimum ima nedozvoljen niz."
    )

    direct_partition = math.fsum(
        partial_sums
    )

    require(
        math.isclose(
            direct_partition,
            partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8
        ),
        "Momentna i direktna normalizacija se razlikuju."
    )

    final_signal = float(
        np.mean(
            signal[
                np.asarray(
                    best_indices,
                    dtype=np.int64
                )
            ]
        )
    )

    # Direktno Qiskit izvrsavanje za
    # pronadjenu najbolju kombinaciju.

    direct_mass = quantum_mass(
        final_signal,
        fit.phases
    )

    require(
        abs(
            direct_mass - best_mass
        ) < 1.0e-8,
        "MAP nije dosledan direktnom Qiskit merenju."
    )

    probability = check_probability(
        direct_mass / partition
    )

    return MAPResult(
        indices=best_indices,
        mass=direct_mass,
        probability=probability,
        signal=final_signal,
        visited=visited,
        allowed=allowed,
        direct_partition=direct_partition
    )


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# P(i pripada S) = 1 - Z(bez i) / Z
#
# Marginale sluze samo za proveru.
# Ne koriste se za izbor NEXT sedmorke.
#
# ======================================================================

def exact_marginals(
    signal,
    coefficients,
    partition,
    k
):

    n = len(signal)

    reduced = np.stack(
        [
            np.delete(
                signal,
                i
            )
            for i in range(n)
        ]
    )

    moments = exact_raw_moments(
        reduced,
        k,
        len(coefficients) - 1
    )

    excluded = (
        moments @ coefficients
    )

    marginals = (
        1.0 - excluded / partition
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# PROVERA CEBISEVLJEVIH POLINOMA
# ======================================================================

def check_chebyshev_qsp():

    for degree in DEGREES:

        phases = np.zeros(
            degree + 1,
            dtype=np.float64
        )

        for x in (
            -1.0,
            -0.75,
            -0.30,
            0.0,
            0.25,
            0.60,
            1.0
        ):

            probability = qsp_probability(
                x,
                phases,
                visibility=1.0
            )

            expected = (
                1.0
                + math.cos(
                    degree * math.acos(x)
                )
            ) / 2.0

            require(
                abs(
                    probability - expected
                ) < 1.0e-9,
                "QSP ne reprodukuje Cebisevljev polinom."
            )


# ======================================================================
# PROVERA INTERPOLACIJE
# ======================================================================

def check_quantum_interpolation():

    for degree in DEGREES:

        phases = initial_phases(
            degree
        )

        coefficients = qsp_coefficients(
            phases
        )

        powers = power_coefficients(
            coefficients
        )

        for x in (
            -1.0,
            -0.83,
            -0.51,
            -0.17,
            0.0,
            0.19,
            0.48,
            0.77,
            1.0
        ):

            direct = quantum_mass(
                x,
                phases
            )

            interpolated = float(
                cheb.chebval(
                    x,
                    coefficients
                )
            )

            standard = float(
                poly.polyval(
                    x,
                    powers
                )
            )

            require(
                abs(
                    direct - interpolated
                ) < 1.0e-9,
                "QSP interpolacija nije tacna."
            )

            require(
                abs(
                    direct - standard
                ) < 1.0e-9,
                "Pretvaranje polinoma nije tacno."
            )


# ======================================================================
# PROVERA PARAMETER-SHIFT GRADIJENTA
# ======================================================================

def check_quantum_gradient():

    phases = initial_phases(
        3
    )

    derivative = qsp_parameter_shift(
        phases
    )

    epsilon = 1.0e-5

    for index in range(
        len(phases)
    ):

        plus = phases.copy()
        minus = phases.copy()

        plus[index] += epsilon
        minus[index] -= epsilon

        upper = power_coefficients(
            qsp_coefficients(
                plus
            )
        )

        lower = power_coefficients(
            qsp_coefficients(
                minus
            )
        )

        numerical = (
            upper - lower
        ) / (
            2.0 * epsilon
        )

        require(
            np.allclose(
                derivative[index],
                numerical,
                atol=1.0e-6,
                rtol=1.0e-5
            ),
            "QSP parameter-shift gradijent nije dosledan."
        )


# ======================================================================
# PROVERA MOMENATA I MAP
# ======================================================================

def check_small_problem():

    signal = np.asarray(
        [
            -0.91,
            0.33,
            -0.47,
            0.81,
            0.14,
            -0.62,
            0.53,
            0.05,
            -0.28,
            0.72,
            -0.11,
        ],
        dtype=np.float64
    )

    n = len(signal)

    degree = 4

    phases = initial_phases(
        degree
    )

    coefficients = qsp_coefficients(
        phases
    )

    powers = power_coefficients(
        coefficients
    )

    fit = QuantumFit(
        degree=degree,
        phases=phases,
        chebyshev=coefficients,
        coefficients=powers,
        train_nll=0.0,
        iterations=0,
        converged=True
    )

    moments = exact_raw_moments(
        signal[None, :],
        K,
        degree
    )[0]

    partition = float(
        moments @ powers
    )

    brute_moments = np.zeros(
        degree + 1,
        dtype=np.float64
    )

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    brute_partition = 0.0

    brute_best = -math.inf

    brute_allowed = 0

    for indices in combinations(
        range(n),
        K
    ):

        index = np.asarray(
            indices,
            dtype=np.int64
        )

        x = float(
            signal[index].mean()
        )

        mass = float(
            cheb.chebval(
                x,
                coefficients
            )
        )

        brute_partition += mass

        brute_marginals[index] += mass

        for order in range(
            degree + 1
        ):

            brute_moments[order] += (
                x ** order
            )

        if longest_run(indices) <= MAX_RUN:

            brute_allowed += 1

            brute_best = max(
                brute_best,
                mass
            )

    require(
        np.allclose(
            brute_moments,
            moments,
            atol=1.0e-9,
            rtol=1.0e-9
        ),
        "Polinomski momenti nisu dosledni."
    )

    require(
        math.isclose(
            partition,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9
        ),
        "Mala normalizacija nije tacna."
    )

    result = exact_global_map(
        signal=signal,
        fit=fit,
        partition=partition,
        max_run=MAX_RUN,
        block_size=5
    )

    require(
        abs(
            result.mass - brute_best
        ) < 1.0e-9,
        "Globalni maksimum nije tacan."
    )

    require(
        result.allowed == brute_allowed,
        "Neispravan broj dozvoljenih sedmorki."
    )

    marginals = exact_marginals(
        signal,
        powers,
        partition,
        K
    )

    require(
        np.allclose(
            marginals,
            brute_marginals / brute_partition,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Marginalne verovatnoce nisu tacne."
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def check_chronology():

    draws = np.asarray(
        [
            [0, 1, 2, 3, 4, 6, 8],
            [0, 1, 3, 5, 6, 7, 9],
            [1, 2, 3, 4, 5, 7, 8],
            [0, 2, 4, 5, 6, 8, 9],
            [0, 1, 2, 4, 6, 7, 9],
            [1, 2, 3, 5, 6, 7, 8],
            [0, 2, 3, 4, 7, 8, 9],
            [0, 1, 3, 4, 5, 6, 9],
        ],
        dtype=np.int16
    )

    incidence = incidence_matrix(
        draws,
        10
    )

    for parameters in SIGNAL_PARAMETERS:

        complete = historical_signals(
            incidence,
            parameters
        )

        for t in range(
            1,
            len(draws)
        ):

            partial = historical_signals(
                incidence[:t],
                parameters
            )

            require(
                np.allclose(
                    complete[t],
                    partial[-1],
                    atol=TOL,
                    rtol=0.0
                ),
                "Buduci rezultat menja raniji signal."
            )


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj kombinacija za Loto 7/39."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        0.0 < VISIBILITY < 1.0,
        "Vidljivost mora biti izmedju nule i jedan."
    )

    require(
        len(SIGNAL_PARAMETERS) > 0,
        "Nema parametara istorijskog signala."
    )

    for parameters in SIGNAL_PARAMETERS:

        require(
            0.0
            < parameters.slow
            < parameters.medium
            < parameters.fast
            < 1.0,
            "Neispravne vremenske skale."
        )

    check_chebyshev_qsp()

    check_quantum_interpolation()

    check_quantum_gradient()

    check_small_problem()

    check_chronology()


# ======================================================================
# REZULTAT
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float
    test_nll: float

    numbers: tuple

    probability: float

    degree: int

    parameters: SignalParameters

    fit: QuantumFit

    signal: np.ndarray

    marginals: np.ndarray

    partition: float

    visited: int
    allowed: int

    history_size: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    incidence = incidence_matrix(
        draws,
        N
    )

    count = len(draws)

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        2 <= train_end < valid_end < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. IZBOR STEPENA POLINOMA I VREMENSKIH SKALA
    # --------------------------------------------------------------

    selection = select_quantum_model(
        draws=draws,
        incidence=incidence,
        train_end=train_end,
        valid_end=valid_end
    )

    # --------------------------------------------------------------
    # 2. HRONOLOSKA PRIPREMA
    # --------------------------------------------------------------

    dataset = prepare_dataset(
        draws,
        incidence,
        selection.signal_parameters
    )

    repeated_validation = interval_nll(
        dataset,
        selection.fit.coefficients,
        train_end,
        valid_end
    )

    require(
        abs(
            repeated_validation
            - selection.validation_nll
        ) < 1.0e-9,
        "Validacija nije hronoloski dosledna."
    )

    # --------------------------------------------------------------
    # 3. UCENJE NA TRENINGU I VALIDACIJI
    # --------------------------------------------------------------

    test_fit = fit_quantum_model(
        dataset=dataset,
        degree=selection.degree,
        stop=valid_end,
        starting_phases=selection.fit.phases
    )

    # --------------------------------------------------------------
    # 4. NEZAVISNI TEST
    # --------------------------------------------------------------
    #
    # QSP faze su zakljucane tokom testa.
    # Istorijski signal se azurira hronoloski.
    # --------------------------------------------------------------

    test_nll = interval_nll(
        dataset,
        test_fit.coefficients,
        valid_end,
        count
    )

    # --------------------------------------------------------------
    # 5. ZAVRSNO UCENJE NA CELOJ ISTORIJI
    # --------------------------------------------------------------

    final_fit = fit_quantum_model(
        dataset=dataset,
        degree=selection.degree,
        stop=count,
        starting_phases=test_fit.phases
    )

    # --------------------------------------------------------------
    # 6. NEXT KVANTNI SIGNAL
    # --------------------------------------------------------------

    next_signal = (
        dataset.signals[-1].copy()
    )

    require(
        np.all(np.isfinite(next_signal)),
        "NEXT signal nije konacan."
    )

    partition = next_partition(
        dataset,
        final_fit
    )

    # --------------------------------------------------------------
    # 7. PROVERA TACNIH MARGINALNIH VEROVATNOCA
    # --------------------------------------------------------------

    marginals = exact_marginals(
        signal=next_signal,
        coefficients=final_fit.coefficients,
        partition=partition,
        k=K
    )

    # --------------------------------------------------------------
    # 8. EXACT GLOBAL MAP
    # --------------------------------------------------------------

    result = exact_global_map(
        signal=next_signal,
        fit=final_fit,
        partition=partition,
        max_run=MAX_RUN,
        block_size=MAP_BLOCK
    )

    require(
        result.visited == TOTAL,
        "Nisu pregledane sve sedmorke."
    )

    require(
        0 < result.allowed <= TOTAL,
        "Neispravan broj dozvoljenih kombinacija."
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )

    return PredictionResult(
        path=path,
        validation_nll=selection.validation_nll,
        test_nll=test_nll,
        numbers=numbers,
        probability=result.probability,
        degree=selection.degree,
        parameters=selection.signal_parameters,
        fit=final_fit,
        signal=next_signal,
        marginals=marginals,
        partition=partition,
        visited=result.visited,
        allowed=result.allowed,
        history_size=count
    )


# ======================================================================
# PROVERA IDENTICNIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        signal_difference = float(
            np.max(
                np.abs(
                    first.signal
                    - second.signal
                )
            )
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif (
            first.degree == second.degree
            and signal_difference < 1.0e-11
            and np.allclose(
                first.fit.coefficients,
                second.fit.coefficients,
                atol=1.0e-11,
                rtol=0.0
            )
        ):

            print(
                "Kvantni modeli su numericki isti."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razliciti ulazi daju isti NEXT."
            )

            print(
                "Marginalna provera nije utvrdila razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika margina | {marginal_difference:.12e}"
            )

            print(
                f"Razlika signala | {signal_difference:.12e}"
            )

            print(
                f"Razlika MAP P   | {probability_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)
    print("Quantum Polynomial Regression V1")
    print("Qiskit QSP | Chebyshev Degrees 2-3-4")
    print("Trainable Quantum Phases | Parameter Shift")
    print("Exact Polynomial Moments | Exact Global MAP")
    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"QSP        | DEGREE {result.degree}"
    )

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"PRELAZI    | {result.history_size - 1}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"PARTITION  | {result.partition:.12e}"
        )

        print(
            f"PREGLEDANO | {result.visited}"
        )

        print(
            f"DOZVOLJENO | {result.allowed}"
        )

        print(
            f"ITERACIJE  | {result.fit.iterations}"
        )

        print(
            f"KONVERGENC | {result.fit.converged}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )

        print(
            "QSP FAZE   |",
            np.array2string(
                result.fit.phases,
                precision=8
            )
        )

        print(
            "CEBISEVLJEV|",
            np.array2string(
                result.fit.chebyshev,
                precision=8
            )
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()
    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Polynomial Regression V1
Qiskit QSP | Chebyshev Degrees 2-3-4
Trainable Quantum Phases | Parameter Shift
Exact Polynomial Moments | Exact Global MAP
==================================================================

loto7_4744_k103.csv
QSP        | DEGREE 2
VALIDACIJA | NLL 16.54769600
TEST       | NLL 16.54824156
NEXT       | 03 06 13 14 17 32 34

loto7_4744_k103_loto_2994.csv
QSP        | DEGREE 2
VALIDACIJA | NLL 16.54853675
TEST       | NLL 16.54812690
NEXT       | 18 20 31 32 36 38 39

loto7_4744_k103_loto_plus_1750.csv
QSP        | DEGREE 3
VALIDACIJA | NLL 16.54902147
TEST       | NLL 16.55090372
NEXT       | 02 04 07 28 34 36 39

==================================================================
"""



"""
Modelovanje nelinearnih zavisnosti pomoću polinomskih članova višeg reda.

Za NEXT:
- Kvantne polinomske transformacije preko Čebiševljevih polinoma.
- Interakcije drugog, trećeg i četvrtog stepena između istorijskih ulaza.
- Quantum Signal Processing (QSP) kroz Qiskit.
- Adaptivni izbor stepena polinoma hronološkom validacijom.
- Zajedničku raspodelu sedmorki i Exact Global MAP.
Kvantno kolo realizuje polinomsku transformaciju koja neposredno učestvuje u predikciji.

Pravila i konstrukciju QSP kola za stepene 2, 3 i 4.

QSP kolo koje ocenjuje celu sedmorku. Uči samo uglove kvantnih rotacija, a validacija bira stepen polinoma. 
Nezavisnu proveru normalizacije direktnim sabiranjem svih 15.380.937 masa.


- Quantum Signal Processing (QSP).
- Čebiševljevi polinomi drugog, trećeg i četvrtog stepena.
- Učenje faznih parametara Qiskit kola.
- Nelinearne interakcije između brojeva cele sedmorke.
- Tačna normalizacija preko polinomskih momenata.
- Exact Global MAP svih 15.380.937 kombinacija.

Prediktivno jezgro je kvantno. 
Klasični optimizator podešava isključivo uglove kvantnog kola. 
Nema klasičnog ML regresora.


Qiskit direktno formira nelinearni polinom čiji se fazni parametri uče minimizacijom negativne logaritamske verodostojnosti.

Matematička osnova QSP postupka dostupna je u radu A Grand Unification of Quantum Algorithms.

Ugrađene provere obuhvataju:
- Reprodukciju Čebiševljevih polinoma.
- Direktno poređenje interpolacije i Qiskit amplituda.
- Proveru kvantnog gradijenta.
- Hronologiju bez curenja budućih rezultata.
- Dve nezavisne normalizacije raspodele.
- Proveru globalnog maksimuma.
"""

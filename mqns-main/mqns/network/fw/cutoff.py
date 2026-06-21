import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, override

from mqns.entity.memory import MemoryQubit
from mqns.entity.node import QNode
from mqns.network.fw.fib import FibEntry
from mqns.network.fw.message import CutoffDiscardMsg
from mqns.models.epr.werner import WernerStateEntanglement
from mqns.simulator import Simulator, Time, func_to_event
from mqns.utils import log

if TYPE_CHECKING:
    from mqns.network.fw.forwarder import Forwarder


class CutoffScheme(ABC):
    """
    EPR age cut-off scheme.

    This determines how PathInstructions.swap_cutoff is interpreted.
    """

    fw: "Forwarder"
    simulator: Simulator
    node: QNode

    def __init__(self, name: str):
        self.name = name
        """Scheme name."""

    def __repr__(self):
        return f"<{self.name}>"

    def install(self, fw: "Forwarder"):
        self.fw = fw
        self.simulator = fw.simulator
        self.node = fw.node

    @classmethod
    def of(cls, fw: "Forwarder"):
        """
        Retrieve subclass instance from forwarder.
        """
        assert isinstance(fw.cutoff, cls)
        return fw.cutoff

    def initiate_discard(self, qubit: MemoryQubit, fib_entry: FibEntry, *, round=-1):
        """
        Discard a qubit that has exceeded cutoff time at the local forwarder.

        This is called by CutoffScheme subclass.

        Args:
            round: -1 for swap_cutoff; nonnegative number for purif round.
        """
        fw = self.fw

        # find EPR partner
        _, epr = fw.memory.read(qubit.addr, has=self.fw.epr_type, set_fidelity=True, remove=True)
        partner = epr.dst if epr.src == self.node else epr.src
        assert partner is not None

        log.debug(f"{self.node}: local cutoff discard epr={epr.name} addr={qubit.addr} round={round} partner={partner.name}")

        # discard primary qubit
        fw.cnt.increment_n_cutoff(round, True)
        fw.release_qubit(qubit)

        # ask partner to discard secondary qubit
        msg: CutoffDiscardMsg = {
            "cmd": "CUTOFF_DISCARD",
            "path_id": fib_entry.path_id,
            "epr": epr.name,
            "round": round,
        }
        fw.send_msg(partner, msg, fib_entry)

    def handle_discard(self, msg: CutoffDiscardMsg):
        """
        Discard a qubit that has exceeded cutoff time at the remote forwarder.

        This is called by ProactiveForwarder upon receiving a CUTOFF_DISCARD message.
        """
        fw = self.fw
        epr_name = msg["epr"]
        round = msg["round"]

        # find qubit
        qm_tuple = fw.memory.read(epr_name, remove=True)
        if qm_tuple is None:
            log.debug(f"{self.node}: remote cutoff discard epr={epr_name} not exist")
            return
        qubit, _ = qm_tuple
        log.debug(f"{self.node}: remote cutoff discard epr={epr_name} addr={qubit.addr} round={round}")

        # discard secondary qubit
        fw.cnt.increment_n_cutoff(round, False)
        fw.release_qubit(qubit)

    @abstractmethod
    def qubit_is_eligible(self, qubit: MemoryQubit, fib_entry: FibEntry | None) -> None:
        """
        Handle a qubit that has become ELIGIBLE for swapping.
        The qubit would not be consumed.
        """

    @abstractmethod
    def filter_swap_candidate(self, qubit: MemoryQubit) -> bool:
        """
        Determine whether a qubit can be used as swap candidate.
        """

    @abstractmethod
    def before_swap(self, mq0: MemoryQubit, mq1: MemoryQubit | None, fib_entry: FibEntry | None) -> None:
        """
        Handle a pair of qubits before swapping, or one qubits stored for future swapping.
        This should be invoked in the same time_slot as qubit_is_eligible.

        Args:
            mq0: Newly eligible qubit.
            mq1: If None, mq0 is stored; otherwise, mq0-mq1 will swap.
        """


class CutoffSchemeWaitTimeCounters:
    def __init__(self):
        self.wait_values: list[int] | None = None
        """wait time values for waited qubits before swap, in time_slots"""

    def enable_collect_all(self) -> None:
        """Enable collecting all values for histogram generation."""
        self.wait_values = []


class CutoffSchemeWaitTime(CutoffScheme):
    """
    EPR age cut-off with individual wait-time budget.

    This cut-off scheme assigns a wait-time budget to each repeater node along a path.
    The controller provides these wait-time budgets in ``PathInstructions.swap_cutoff`` field.

    Each node individually tracks how long an EPR has been waiting in memory until it can be swapped.
    If an EPR has waited for more than the budget at this node, it cannot be used in a swap and should
    be released to make room for a new EPR.
    """

    def __init__(self, name="wait-time"):
        super().__init__(name)

        self.cnt = CutoffSchemeWaitTimeCounters()

    @override
    def qubit_is_eligible(self, qubit: MemoryQubit, fib_entry: FibEntry | None) -> None:
        qubit.cutoff = None

        if fib_entry is None:
            return
        wait_budget = fib_entry.swap_cutoff[fib_entry.own_idx]
        if wait_budget is None:
            return

        now = self.simulator.tc
        deadline = now + wait_budget
        qubit.cutoff = (now, deadline)

    @override
    def filter_swap_candidate(self, qubit: MemoryQubit) -> bool:
        return qubit.cutoff is None or qubit.cutoff[1] >= self.simulator.tc

    @override
    def before_swap(self, mq0: MemoryQubit, mq1: MemoryQubit | None, fib_entry: FibEntry | None) -> None:
        if mq0.cutoff is None:
            return
        assert fib_entry is not None

        now, deadline = mq0.cutoff
        if mq1 is None:
            discard_event = func_to_event(deadline, self.initiate_discard, mq0, fib_entry)
            mq0.set_event(CutoffSchemeWaitTime, discard_event)
            self.simulator.add_event(discard_event)
            return

        if mq1.cutoff is None:
            return

        if self.cnt.wait_values is not None:
            t0, _ = mq1.cutoff
            self.cnt.wait_values.append((now - t0).time_slot)

        mq1.set_event(CutoffSchemeWaitTime, None)
        mq1.cutoff = None


class CutoffSchemeFidelity(CutoffScheme):
    """
    EPR fidelity cutoff: descarta EPRs cuja fidelidade prevista cairá abaixo de f_min.

    Assume EPRs no estado Werner com decaimento por defasagem (dephasing) em ambos os
    nós extremos (rede homogênea). Ao marcar um qubit como ELIGIBLE, calcula
    analiticamente o instante em que F(t) cruzará f_min e agenda um descarte preventivo.

    Modelo: w(t) = w₀ · exp(-2t / T), F(t) = (3w(t) + 1) / 4
    onde T = t_cohere em time_slots do nó local.

    Só tem efeito se f_min > 0.25, pois é o valor assintótico do estado Werner
    sob defasagem (w → 0 implica F → 0.25).

    Compatível apenas com WernerStateEntanglement; para outros modelos de EPR
    nenhum cutoff é aplicado.
    """

    def __init__(self, f_min: float, name: str = "fidelity-cutoff"):
        super().__init__(name)
        assert 0.0 <= f_min <= 1.0, "f_min must be in [0.0, 1.0]"
        self.f_min = f_min
        self._w_min = (f_min * 4.0 - 1.0) / 3.0  # threshold no parâmetro Werner

    def _w_at(self, epr: WernerStateEntanglement, now: Time) -> float:
        """Werner parameter actual em `now`, extrapolado a partir de epr.fidelity_time."""
        if epr.fidelity_time is Time.SENTINEL:
            return epr.w
        T = self.fw.memory.t_decohere.time_slot
        if T == 0:
            return epr.w
        dt = (now - epr.fidelity_time).time_slot
        return epr.w * math.exp(-2.0 * dt / T)

    def _deadline(self, epr: WernerStateEntanglement, now: Time) -> Time | None:
        """Calcula quando F cruzará f_min. Retorna None se nunca ocorrer."""
        if self._w_min <= 0.0:
            return None  # f_min ≤ 0.25: never triggered
        w_now = self._w_at(epr, now)
        if w_now <= self._w_min:
            return now  # already below threshold
        T = self.fw.memory.t_decohere.time_slot
        if T == 0:
            return None
        dt_slots = T / 2.0 * math.log(w_now / self._w_min)
        return self.simulator.time(time_slot=int(now.time_slot + dt_slots))

    @override
    def qubit_is_eligible(self, qubit: MemoryQubit, fib_entry: FibEntry | None) -> None:
        qubit.cutoff = None
        if fib_entry is None:
            return
        result = self.fw.memory.read(qubit.addr)
        if result is None:
            return
        _, epr = result
        if not isinstance(epr, WernerStateEntanglement):
            return
        now = self.simulator.tc
        deadline = self._deadline(epr, now)
        if deadline is not None:
            qubit.cutoff = (now, deadline)

    @override
    def filter_swap_candidate(self, qubit: MemoryQubit) -> bool:
        if qubit.cutoff is None:
            return True
        return qubit.cutoff[1] >= self.simulator.tc

    @override
    def before_swap(self, mq0: MemoryQubit, mq1: MemoryQubit | None, fib_entry: FibEntry | None) -> None:
        if mq0.cutoff is None:
            return
        assert fib_entry is not None
        _, deadline = mq0.cutoff
        if mq1 is None:
            ev = func_to_event(deadline, self.initiate_discard, mq0, fib_entry)
            mq0.set_event(CutoffSchemeFidelity, ev)
            self.simulator.add_event(ev)
            return
        if mq1.cutoff is None:
            return
        mq1.set_event(CutoffSchemeFidelity, None)
        mq1.cutoff = None

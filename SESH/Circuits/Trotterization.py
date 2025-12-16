#File with the goal of implementing Suzuki Trotter decompositions for arbitrary (non-commuting) unitaries
#For optimal Suzuki-Trotter decompositions for the n'th order deomposition we would want to minimize the gate count required ot simulate the unitaries. Assuming that each unitary gate count is independant of t
#i.e. U(t) has the same gate count as U(t/2), then the optimal ST-decomp for simulation requires optimal choice of the n pairs of decomposed unitaries.

from qiskit.circuit import QuantumCircuit


def pair_ordering_choices(n_order):
    """
    Generates the optimal unitary orderings for the terms in an n'th order Suzuki-Trotter decomposition. Assumes an initial trivial ordering of (\prod_{i=1}^n U_i(t/n))n.
    
    :param n_order: Order of Suzuki-Trotter decomposition for which the optimal unitary ordering should be generated
    :return order: List of optimal orderings. For an n'th order deocmposition elements of the returned list are order[i] = 1 if its optimal to invert the ordering of time step i.
    """
    
    #I think you actually just neeed to flip every other one for optimal ordering so its a one liner lol
    #order_lists = [[0,1] for i in range(n_order)]
    
    #Generate the final order list where an element of 1 corresponds to a swap
    #order = [order_lists[i][0] for i in range(n_order)]
    
    #One liner
    order = [0 if i%2==0 else 1 for i in range(n_order)]
    
    return order


def generate_unitary_decomposition(unitary_functions,n_order,n_qubits,t):
    order = pair_ordering_choices(n_order)
    qc = QuantumCircuit(n_qubits)
    untitary_list = [unitary_functions[i](t/len(order)) for i in range(1,len(unitary_functions)-1)]
    unitary_list_inv = [untitary_list[-(i+1)] for i in range(len(unitary_functions)-2)]
    qc.append(unitary_functions[0](t/len(order)),range(n_qubits))
    for i in range(len(order)):
        if order[i]==0:
            for j in untitary_list:
                qc.append(j,range(n_qubits))
            if i!=len(order)-1:
                qc.append(unitary_functions[-1](2*t/len(order)),range(n_qubits))
        elif order[i]==1:
            for j in unitary_list_inv:
                qc.append(j,range(n_qubits))
            if i!=len(order)-1:
                qc.append(unitary_functions[0](2*t/len(order)),range(n_qubits))
    if order[-1] ==0:
        qc.append(unitary_functions[-1](t/len(order)),range(n_qubits))
    elif order[-1] ==1:
        qc.append(unitary_functions[0](t/len(order)),range(n_qubits))
    
    return qc

def test_rx(t):
    qc = QuantumCircuit(1)
    qc.rx(t,0)
    qc.name = 'RX('+str(t)+')'

    return qc

def test_ry(t):
    qc = QuantumCircuit(1)
    qc.ry(t,0)
    qc.name = 'RY('+str(t)+')'

    return qc

def test_rz(t):
    qc = QuantumCircuit(1)
    qc.rz(t,0)
    qc.name = 'RZ('+str(t)+')'

    return qc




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
    """Generates a circuit for the n'th order trotter deocmposition unitary that should be implmented n times for time t/n for total propogation time t."""
    order = pair_ordering_choices(n_order)
    qc = QuantumCircuit(n_qubits)
    untitary_list = [unitary_functions[i](t) for i in range(1,len(unitary_functions)-1)]
    unitary_list_inv = [untitary_list[-(i+1)] for i in range(len(unitary_functions)-2)]
    qc.append(unitary_functions[0](t),range(n_qubits))
    for i in range(len(order)):
        if order[i]==0:
            for j in untitary_list:
                qc.append(j,range(n_qubits))
            if i!=len(order)-1:
                qc.append(unitary_functions[-1](2*t),range(n_qubits))
        elif order[i]==1:
            for j in unitary_list_inv:
                qc.append(j,range(n_qubits))
            if i!=len(order)-1:
                qc.append(unitary_functions[0](2*t),range(n_qubits))
    if order[-1] ==0:
        qc.append(unitary_functions[-1](t),range(n_qubits))
    elif order[-1] ==1:
        qc.append(unitary_functions[0](t),range(n_qubits))
    
    qc.name = 'U('+str(t)+')'
    
    return qc

def trotter_decomposition(unitary_functions,n_order,n_time_steps,n_qubits,t):
    """Applies 'n_time_steps' trotter-layers for time t/n_time_steps"""
    qc = QuantumCircuit(n_qubits)
    t_step = t/n_time_steps
    for s in range(n_time_steps):
        qc.append(generate_unitary_decomposition(unitary_functions,n_order,n_qubits,t_step), range(n_qubits))


    return qc


def naive_trotter(unitary_functions,delta_t,n_qubits,t):
    qc = QuantumCircuit(n_qubits)
    n_full_steps = int(t//delta_t)
    last_step = t-n_full_steps*delta_t
    for i in range(n_full_steps):
        for u in unitary_functions:
            qc.append(u(delta_t),range(n_qubits)) 
    if last_step !=0:
        for u in unitary_functions:
            qc.append(u(last_step),range(n_qubits)) 
    
    qc.decompose().draw(output='mpl', filename = '0')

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


#generate_unitary_decomposition([test_rx,test_ry,test_rz],2,1,1).draw(output = 'mpl', filename = '0GUTest')
#trotter_decomposition([test_rx,test_ry,test_rz],2,2,1,1).draw(output = 'mpl', filename = '0TDTest')
#naive_trotter([test_rx,test_ry,test_rz],0.25,1,1.1).draw(output = 'mpl', filename = '0NTTest')

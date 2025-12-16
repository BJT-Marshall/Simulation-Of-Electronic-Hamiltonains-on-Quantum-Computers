from Electronic_Structure_Simulations import circuit_setup, implement_unitary, finish_PEA_and_measure, electronic_structure_simulation, run_simulator, suzuki_trotter_decomp
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator
from Second_Quantised_Operators_Circuit import SecondQuantisedOperatorCircuit
import matplotlib.pyplot as plt
from Trotterization import generate_unitary_decomposition

#H_2 molecule simulation directly from the paper https://arxiv.org/pdf/1001.3855 using the simplified circuits derived in the paper for the case specific simulation of two and three electron interaction terms.

#List of Integrals in Au
h11 = -1.252477
h22 = h11

h33 = -0.475934
h44 = h33

h1221 = 0.674493
h2112 = h1221

h3443 = 0.697397
h4334 = h3443

h1331 = 0.663472
h1441 = h1331
h2332 = h1331
h4224 = h1331
h3113 = h1331
h3223 = h1331
h4114 = h1331
h2442 = h1331

h1313 = 0.181287
h2424 = h1313
h3241 = h1313
h1423 = h1313
h1243 = h1313

#State preperation circuit

state_prep = QuantumCircuit(4)

#Parameters
#t, #Total propogation time
#num_t_steps , #Number of Trotter steps to decompose the circuit into
#num_eval_qubits, #Number of evaluation qubits used to in the phase estimation procedure 

#h_1 (single electron propogators) is simulated by the circuit:

def single_elec_prop_circuit(t):
    H_1 = [['N',h11,[0]],['N',h22,[1]],['N',h33,[2]],['N',h44,[3]]]

    qc = suzuki_trotter_decomp(state_prep.num_qubits,H_1,t,1)
    qc.name = 'One-Elec-Prop(t='+str(t)+')'

    return qc

#h_2 is simulated by two circuits simulating the two electron and three electorn operators respectively


#Two electron propogator circuit is fully given by two_elec_prop_circuit(theta,t) for time step t and theta = h_1423 + h_1243 and is a simplification of the usual 8 terms due to spin orthogonality
def two_elec_prop(gate_string,theta):
    y = UnitaryGate(np.array([[1/np.sqrt(2),1j/np.sqrt(2)],[1j/np.sqrt(2),1/np.sqrt(2)]]), label = "Y")
    ydg = y.adjoint()
    ydg.label = "Ydg"
    circuit = QuantumCircuit(len(gate_string)+1)
    for i in range(1,1+len(gate_string)):
        if gate_string[i-1] == "H":
            circuit.h(i)
        elif gate_string[i-1] == "Y":
            circuit.append(y,[i])
    for i in range(1,1+len(gate_string)-1):
        circuit.cx(i,i+1)
    circuit.crz(theta,0,circuit.num_qubits-1)
    for i in range(1+len(gate_string)-1,1,-1):
        circuit.cx(i-1,i)
    for i in range(1,1+len(gate_string)):
        if gate_string[i-1] == "H":
            circuit.h(i)
        elif gate_string[i-1] == "Y":
            circuit.append(ydg,[i])


    return circuit
        

def two_elec_prop_circuit(theta,t):
    circuit = QuantumCircuit(5)
    for string in ["HHYY","YYHH","HYYH","YHHY"]:
        circuit.append(two_elec_prop(string,-theta*t/4),range(circuit.num_qubits))

    circuit.name = 'Two-Elec-Prop(t='+str(t)+')'
    
    return circuit

#Three electron circuit is fully realised by three_elec_prop_circuit(nus,t) where t is the time step and nus are the list of angle terms n_pq = 1/4(h_pqqp - hpqpq*delta_(sigma_p sigma_q)). Each term commutes and can be realised in any order

def T_gate(theta):
    T_theta_matrix = np.array([[1,0],[0,np.exp(-1j*theta)]])
    gate = UnitaryGate(T_theta_matrix, label = 'T('+str(theta/np.pi)+'$\\pi$)')

    return gate

def three_elec_prop(theta,qubits):
    qc = QuantumCircuit(5)
    qc.cx(qubits[0],qubits[1])
    qc.crz(theta,0,qubits[1])
    qc.cx(qubits[0],qubits[1])

    return qc

def three_elec_prop_circuit(Theta,thetas,nus,t):
    qc = QuantumCircuit(5)
    #One and two-local interactions
    qc.append(T_gate(Theta),[0])
    for i in range(len(thetas)):
        qc.crz(thetas[i]*t,0,i+1)
    #Three local interactions
    for nu in nus:
        qc.append(three_elec_prop(nu[0]*t,nu[1]),range(qc.num_qubits))

    qc.name = 'Three-Elec-Prop(t='+str(t)+')'

    return qc


#All circuits now are implemented. The whole circuit must now be trotterized and then passed into the electronic_structure_simulation function to be appended to the state preperation circuit and the PEA performed 
#to estimate the unitary (energy) eigenvalue.


#To pass the x-elec-prop unitary functions directly into the generate_unitary_decomposition function they need to be wrapped with all parameters but t being already passed, except single electron propogators that is already in that form

#Parameters from paper:

#Two Elec Prop Circuit:

theta_ = h1423 + h1243

#Three Elec Prop Circuit:

Theta_terms = [h1221,h1331-h1313,h1441,h2332,h2442-h2424,h3443] #sum_(p<q) (h_pqqp - h_pqpq*delta_(sigma_p,sigma_q)). sigma(|chi_1>) = sigma(|chi_3>) = |alpha>, sigma(|chi_2>) = sigma(|chi_4>) = |beta>
Theta = 1/4*sum(Theta_terms)

#theta_p = sum_(q:q!=p) (h_pqqp - h_pqpq*delta_(sigma_p,sigma_q))
theta_1 = h1221 + h1331 - h1313 + h1441
theta_2 = h2112 + h2332 + h2442 - h2424
theta_3 = h3113 - h1313 + h3223 + h3443
theta_4 = h4114 + h4224 - h2424 + h4334

thetas = [theta_1,theta_2,theta_3,theta_4]

#nu_pq = 1/4*(h_pqqp - h_pqpq*delta_(sigma_p,sigma_q))
#nus list has elements nus[i] = [nu_i,[qubits_i]]

#34, 24, 14, 23, 13 12
nus = [[1/4*h1221,[1,2]],[1/4*(h1331 - h1313),[1,3]],[1/4*h2332,[2,3]],[1/4*h1441,[1,4]],[1/4*(h2442 - h2424),[2,4]],[1/4*h3443,[3,4]]]


def one_ep(t):
    qc = single_elec_prop_circuit(t)

    return qc

def two_ep(t):
    qc = two_elec_prop_circuit(theta_,t)

    return qc

def three_ep(t):
    qc = three_elec_prop_circuit(Theta,thetas,nus,t)

    return qc


#Putting it all together to generate the H_2 simulation circuit for time t, number of time steps (trotter order) num_t_steps, number of evaluation qubits num_eval_qubits and state preperation circuit state_prep

def generate_H_2_circuit(t,num_t_steps,num_eval_qubits,state_prep):

    #These can now be passed into the Trotterization method:
    trotterized_circ = generate_unitary_decomposition([one_ep,two_ep,three_ep],num_t_steps,5,t)

    #Simulate the trotter decomposition correctly to perform PEA and read out the eigenvalue
    sim_circ = electronic_structure_simulation(4,num_eval_qubits,[trotterized_circ],state_prep)

    return sim_circ


def phase_to_energy(phase,t):
    """
    :param phase: Estimated phase from simulation
    :param t: Total simulation time from simulation
    """
    
    return 1j*np.log(phase)/t

#the function 'run_simulator' can then be run on the returned circuit to run it on the AERSimulator and return the estimated unitary eigenvalue of the simulated unitary. Passing this into the phase_to_energy function returns
#the estimated energy eigenvalue of simulated hamiltonian.













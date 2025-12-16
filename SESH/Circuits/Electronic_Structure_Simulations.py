from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Pauli, SparsePauliOp
from qiskit.circuit.library import UnitaryGate
from qiskit.circuit import Qubit
import numpy as np
import matplotlib.pyplot as plt
from qiskit.circuit.library import phase_estimation, StatePreparation, Initialize
from qiskit_aer import AerSimulator
#Local files
from PEA import eigenvalue_from_results_obj, inverse_QFT
from Second_Quantised_Operators_Circuit import SecondQuantisedOperatorCircuit


#Electronic Structure Simulations

def circuit_setup(num_sim_qubits,num_eval_qubits,state_prep_circuit = None):
    """
    Function for initialising the simulation circuit given a state preperation circuit and sizes of the simulation and evaluation registers.
    Performs Hadamard transformations on all evaluation qubits and the input state preperation circuit on the simulation qubits.
    Qubit ordering: [eval_qubits,sim_qubits]
    """
    circuit = QuantumCircuit(num_sim_qubits+num_eval_qubits,num_eval_qubits)
    circuit.h(range(num_eval_qubits))
    if state_prep_circuit!=None:
        circuit.append(state_prep_circuit,range(num_eval_qubits,num_sim_qubits+num_eval_qubits))
    
    circuit.barrier()

    return circuit


def implement_unitary(current_circuit,unitary,control_qubit):
    """
    Takes a preconstructed unitary in gate form with control operations specified to be dependant on an a first, additional isolated local qubit and appends it into the inputed circuit attaching control to a specified evaluation qubit in the current circuit. 
    For the purpose of phase estimation, this function will be called k-times for k-evaluation qubits iterating accross the evaluation qubits to estimate the phase of the unitary.
    Format of control_qubit input is the integer reffering to its index in the evaluation register. As this is first in the qubit ordering here anyway it doesnt matter.
    """
    num_eval_qubits = current_circuit.num_qubits - unitary.num_qubits+1
    qubit_map = [control_qubit]
    for i in range(num_eval_qubits,unitary.num_qubits-1+num_eval_qubits):
        qubit_map.append(i)
    current_circuit.append(unitary,qubit_map)

    return current_circuit


def finish_PEA_and_measure(current_circuit):
    """
    Takes the circuit after application of the relevant unitaries the appropriate amount of times and completes the phase estimation algorithm through application of and inverse quantum fouier transform 
    and measurement of the evaluation qubits to the appropriate classical registers. 
    """
    QFT = inverse_QFT(current_circuit.num_clbits)
    register_map = range(current_circuit.num_clbits)
    current_circuit.append(QFT,register_map)
    current_circuit.barrier()
    current_circuit.measure(register_map,register_map)

    return current_circuit


#Now to put it together to apply the unitary the correct number of times to perform PEA.

def electronic_structure_simulation(num_sim_qubits,num_eval_qubits,unitaries,state_prep_circuit = None):
    """Puts it all together! Takes a list of unitary operations in gate or circuit form (no barriers allowed it must be convertable to a gate) and applies them all sequentially and repeats this composite operation according to the phase estimation algorithm procedure."""
    qc = circuit_setup(num_sim_qubits,num_eval_qubits,state_prep_circuit)
    qc.barrier()
    labels = [unitary.name for unitary in unitaries]
    unitaries = [unitary for unitary in unitaries]
    for i in range(num_eval_qubits):
        for k in range(2**i):
            for unitary in unitaries:
                label = labels[unitaries.index(unitary)]
                #unitary_temp = unitary**(2**i)
                unitary_temp = unitary
                #unitary_temp.name = label+"^"+str(2**i)
                unitary_temp.name = label
                qc=implement_unitary(qc,unitary_temp,i)
        qc.barrier()
    qc = finish_PEA_and_measure(qc)

    return qc

def run_simulator(circuit):
    simulator = AerSimulator()
    circ = transpile(circuit, simulator)
    e_value = eigenvalue_from_results_obj(simulator.run(circ, memory = True).result(),circ)

    return e_value

#Suzuki Trotter Decomp
#Want to pass the set of unitaries ALREADY in the suzuki trotter decomp form into the electronic_structure_simulation function


#THIS NOW TAKES IN AN INSTANCE OF THE SECONDQUANTISEDOPERATORCIRCUIT OBJECT AND THE UNITARY PARAMETERS AND APPLYIES THE OPERATORS TO THE CIRCUIT INSTNACE ACCORDINGLY
#THE OPERATORS ARE PASSED IN AS A LIST OF STRINGS ['N','DE','E',...] that correspond to N = Number operator for example. Need an elif

#unitary_list = [['DE',-1.25768,[2,4,7,8],['E',-0.4563,[3,4]],...] for example is the form of hamiltonian needed

def suzuki_trotter_decomp(num_simulation_qubits,hamiltonian_list,total_evolution_time,num_time_steps,circuit_label = "Unitary"):
    """Takes in a list of hamiltonian terms in the form given bellow, total time and number of times steps. 
    I think this is unoptimized as the point of a S-T decomp is to rearrange the terms.
    hamiltonian_list: [['E',-1.2563,[0,3]], ['DE',-1.2563,[1,3,4,6]], ...]
    """
    circuit_object = SecondQuantisedOperatorCircuit(num_simulation_qubits,circuit_label)
    time_steps = [total_evolution_time / num_time_steps for i in range(num_time_steps)]
    for t in time_steps:
        for term in hamiltonian_list:
            circuit_object.apply_gate(term[0],term[1]*t,term[2])
    
    return circuit_object.circuit


#So to put it together we want a) unitary circuit generator functions, b) pass unitary parameters and generator functions into the suzuki trotter decomp function, 
#c) pass the returned list of unitaries into the electronic structure simulation function to get the circuit for the simulation. 
#Also the suzuki trotter decomp can just output one unitary that is the S-T decomp of the whole hamiltonian and this can just be passed into the simualtion fucntion alone.


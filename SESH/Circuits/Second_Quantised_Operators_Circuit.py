from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Pauli, SparsePauliOp
from qiskit.circuit.library import UnitaryGate
import numpy as np
import matplotlib.pyplot as plt

class SecondQuantisedOperatorCircuit:

    def __init__(self,number_simulation_qubits,circuit_label = None):
        self.circuit = QuantumCircuit(number_simulation_qubits+1)
        self.nq = number_simulation_qubits
        self.circuit_list = []
        if circuit_label != None:
            self.circuit.name = circuit_label


    #'apply_gate' and take in (self,key,theta,qubits) i.e. ('E',-1.2564,[3,4]). Now the Trotter function looks like 'for u in unitaries: circuit.apply_gate(u[0],u[1],u[2])'
    def apply_gate(self,key,theta,qubits):
        if key == 'N':
            self.number_operator(theta,qubits)
        elif key == 'E':
            self.excitation_operator(theta,qubits)
        elif key == 'CE':
            self.coulomb_exchange_operator(theta,qubits)
        elif key == 'NE':
            self.number_excitation_operator(theta,qubits)
        elif key == 'DE':
            self.double_excitation_operator(theta,qubits)
        else:
            print("ERROR: Key "+str(key)+" has no known associated operator for implementation.")
        
        return self.circuit
    

    #Utility to create a global phase rotation gate for use in some operators.
    def G_theta_gate(self,theta):
        """Theta passed in radians"""
        G_theta_matrix = np.array([[np.exp(-1j*theta),0],[0,np.exp(-1j*theta)]])
        gate = UnitaryGate(G_theta_matrix, label = 'G('+str(theta/np.pi)+'$\\pi$)')
        
        return gate

    #Define a a set of methods to add the second quantised operators to this circuit with theta dependant gates being controlled dependant on the first qubit

    def number_operator(self,theta,qubits):
        """
        Unitary implementation of the second quantised operator $o=a_p^\\dg a_p$, where qubit indices correspond to orbital indices such that |1> indicates an occupied orbital and |0> an unoccupied orbital. 
        theta (float): Argument passed into the rotation operators, passed in radians.
        qubits (list): A list of qubit indices starting at zero that map the operator to the correct qubit, i.e. qubits = [0] maps the operator to the first orbital.
        """
        qubits = [qubits[i]+1 for i in range(len(qubits))]
        T_theta_matrix = np.array([[1,0],[0,np.exp(-1j*theta)]])
        gate = UnitaryGate(T_theta_matrix, label = 'T('+str(theta/np.pi)+'$\\pi$)')
        gate = gate.control(1)
        self.circuit.append(gate,[0,qubits[0]])
        
        return self.circuit
    
    def excitation_operator(self,theta,qubits):
        """
        Unitary implementation of the second quantised operator $o=a_p^\\dg a_q+a_q^\\dg a_p$, where qubit indices correspond to orbital indices such that |1> indicates an occupied orbital and |0> an unoccupied orbital. 
        theta (float): Argument passed into the rotation operators, passed in radians.
        qubits (list): A list of qubit indices starting at zero that map the operator to the correct qubit, i.e. qubits = [0] maps the operator to the first orbital.
        """
        qubits = [qubits[i]+1 for i in range(len(qubits))]
        for j in ["h","y"]:
            for i in qubits:
                if j == "h":
                    self.circuit.h(i)
                elif j == "y":
                    self.circuit.y(i)
            #Tower of CNOT's
            for i in range(qubits[0],qubits[1]):
                self.circuit.cx(i,i+1)
            self.circuit.crz(theta,0,qubits[1])
            #Reverse Tower of CNOT's
            for i in range(qubits[1],qubits[0],-1):
                self.circuit.cx(i-1,i)
            for i in qubits:
                if j == "h":
                    self.circuit.h(i)
                elif j == "y":
                    self.circuit.y(i)

        return self.circuit
    
    def coulomb_exchange_operator(self,theta,qubits):
        """
        Unitary implementation of the second quantised operator $o=a_p^\\dg a_q^\\dg a_q a_p$, where qubit indices correspond to orbital indices such that |1> indicates an occupied orbital and |0> an unoccupied orbital. 
        theta (float): Argument passed into the rotation operators, passed in radians.
        qubits (list): A list of qubit indices starting at zero that map the operator to the correct qubit, i.e. qubits = [0] maps the operator to the first orbital.
        """
        qubits = [qubits[i]+1 for i in range(len(qubits))]
        self.circuit.append(self.G_theta_gate(theta),[qubits[0]])
        for i in qubits:
            self.circuit.crz(theta,0,i)
        self.circuit.cx(qubits[0],qubits[1])
        self.circuit.crz(theta,0,qubits[1])
        self.circuit.cx(qubits[0],qubits[1])

        return self.circuit
    
    def number_excitation_operator(self,theta,qubits):
        """
        Unitary implementation of the second quantised operator $o=a_p^\\dg a_q^\\dg a_q a_r + a_r^\\dg a_q^\\dg a_q a_p$, where qubit indices correspond to orbital indices such that |1> indicates an occupied orbital and |0> an unoccupied orbital. 
        theta (float): Argument passed into the rotation operators, passed in radians.
        qubits (list): A list of qubit indices starting at zero that map the operator to the correct qubit, i.e. qubits = [0] maps the operator to the first orbital. for qubits = [p,q,r], q must lie in the range (p,r).
        """
        qubits = [qubits[i]+1 for i in range(len(qubits))]
        ends = [qubits[0],qubits[2]]
        for M in ["h","y"]:
            if M == "h":
                for i in ends:
                    self.circuit.h(i)
            elif M == "y":
                for i in ends:
                    self.circuit.y(i)
            for i in range(qubits[0],qubits[1]-1):
                self.circuit.cx(i,i+1)
            self.circuit.cx(qubits[1]-1,qubits[1]+1)
            for i in range(qubits[1]+1,qubits[2]):
                self.circuit.cx(i,i+1)
            self.circuit.crz(theta, 0,qubits[2])
            for i in range(qubits[2],qubits[1]+1,-1):
                self.circuit.cx(i-1,i)
            self.circuit.cx(qubits[1]-1,qubits[1]+1)
            for i in range(qubits[1],qubits[0],-1):
                self.circuit.cx(i-1,i)
            if M == "h":
                for i in ends:
                    self.circuit.h(i)
            elif M == "y":
                for i in ends:
                    self.circuit.y(i)

        return self.circuit
    
    def double_excitation_operator(self,theta,qubits):
        """
        Unitary implementation of the second quantised operator $o=a_p^\\dg a_q^\\dg a_r a_s + a_s^\\dg a_r^\\dg a_p a_q$, where qubit indices correspond to orbital indices such that |1> indicates an occupied orbital and |0> an unoccupied orbital. 
        theta (float): Argument passed into the rotation operators, passed in radians.
        qubits (list): A list of qubit indices starting at zero that map the operator to the correct qubit, i.e. qubits = [0] maps the operator to the first orbital.
        """
        qubits = [qubits[i]+1 for i in range(len(qubits))]
        operator_strings = ["HHHH","YYYY","HYHY","YHYH","YYHH","HHYY","YHHY","HYYH"]
        for string in operator_strings:
            for i in range(len(string)):
                if string[i] == "H":
                    self.circuit.h(qubits[i])
                elif string[i] == "Y":
                    self.circuit.y(qubits[i])
            for i in range(qubits[0],qubits[1]):
                self.circuit.cx(i,i+1)
            self.circuit.cx(qubits[1],qubits[2])
            for i in range(qubits[2],qubits[3]):
                self.circuit.cx(i,i+1)
            self.circuit.crz(theta, 0,qubits[3])
            for i in range(qubits[3],qubits[2],-1):
                self.circuit.cx(i-1,i)
            self.circuit.cx(qubits[1],qubits[2])
            for i in range(qubits[1],qubits[0],-1):
                self.circuit.cx(i-1,i)
            for i in range(len(string)):
                if string[i] == "H":
                    self.circuit.h(qubits[i])
                elif string[i] == "Y":
                    self.circuit.y(qubits[i])

        return self.circuit


#Testing

#test = SecondQuantisedOperatorCircuit(7)

#test.apply_gate('N',np.pi,[5]) #'N' works!
#test.apply_gate('E',np.pi,[1,4]) #'E' works!
#test.apply_gate('CE',np.pi,[1,4]) #'CE' works!
#test.apply_gate('NE',np.pi,[1,3,6]) #'NE' works!
#test.apply_gate('DE',np.pi,[0,2,4,6]) #'DE' works!
#test.circuit.draw(output='mpl', filename = '1DE.png')
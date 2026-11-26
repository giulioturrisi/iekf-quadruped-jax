import readline

import jax.numpy as jnp
import numpy as np


# IEKFNoise covariances tunable from the console, with a short description.
# Values are entered and shown as standard deviations; the filter stores
# the corresponding diagonal covariance (std^2).
NOISE_FIELDS = {
    "gyro": "gyroscope white noise [rad/s]",
    "accel": "accelerometer white noise [m/s^2]",
    "gyro_bias": "gyroscope bias random walk [rad/s]",
    "accel_bias": "accelerometer bias random walk [m/s^2]",
    "contact": "foot contact velocity noise (slip) [m/s]",
    "default_kinematic": "leg kinematics measurement noise [m]",
}


class ConsoleStateEstimator():
    def __init__(self, estimator_node):
        self.estimator_node = estimator_node

        # Autocomplete setup
        self.commands = [
            "help", "showNoise", "setNoise", "resetNoise", "setContactThreshold",
            "showState", "resetFilter", "closeConsole",
        ]
        readline.set_completer(self.complete)
        readline.parse_and_bind("tab: complete")

        # Keep the startup noise so it can be restored with resetNoise.
        self.initial_noise = self.estimator_node.filter.noise


    def complete(self, text, state):
        options = [cmd for cmd in self.commands if cmd.startswith(text)]
        if state < len(options):
            return options[state]
        else:
            return None

    def showNoise(self, ):
        noise = self.estimator_node.filter.noise
        print("Current noise standard deviations (x, y, z):")
        for name, description in NOISE_FIELDS.items():
            std = np.sqrt(np.diag(np.asarray(getattr(noise, name))))
            print(f"  {name:<18} {np.array2string(std, precision=5)}  # {description}")

    def setNoise(self, ):
        # For each field: one value -> same std on x, y, z; three values -> per-axis std;
        # empty -> keep the current value.
        noise = self.estimator_node.filter.noise
        updates = {}
        for name, description in NOISE_FIELDS.items():
            current = getattr(noise, name)
            std = np.sqrt(np.diag(np.asarray(current)))
            temp = input(f"{name} ({description}) std {np.array2string(std, precision=5)}: ").split()
            if not temp:
                continue
            new_std = np.broadcast_to(np.asarray([float(value) for value in temp]), (3,))
            updates[name] = jnp.diag(jnp.asarray(new_std**2, dtype=current.dtype))

        if not updates:
            print("Noise unchanged")
            return
        self.estimator_node.filter.set_noise(noise._replace(**updates))
        print("New noise applied")
        self.showNoise()

    def resetNoise(self, ):
        self.estimator_node.filter.set_noise(self.initial_noise)
        self.showNoise()

    def showState(self, ):
        if not self.estimator_node.initialized:
            print("Filter not initialized yet (waiting for the first LowState)")
            return
        state = self.estimator_node.estimated_state()
        print("Position world:       ", np.array2string(state["position"], precision=4))
        print("Linear velocity world:", np.array2string(state["linear_velocity"], precision=4))
        print("Orientation (wxyz):   ", np.array2string(state["quat_wxyz"], precision=4))
        print("Gyro bias:            ", np.array2string(state["gyro_bias"], precision=5))
        print("Accel bias:           ", np.array2string(state["accel_bias"], precision=5))
        if self.estimator_node.momentum_based_residuals is not None:
            print("Momentum observer contacts:", self.estimator_node.momentum_based_residuals.contacts.tolist())
        print("Contacts in filter:   ", state["contact_active"].astype(bool).tolist())


    def interactive_command_line(self, ):
        self.print_all_commands()
        while True:
            input_string = input(">>> ")
            try:
                if(input_string == "help"):
                    self.print_all_commands()

                elif(input_string == "showNoise"):
                    self.showNoise()

                elif(input_string == "setNoise"):
                    self.setNoise()

                elif(input_string == "resetNoise"):
                    self.resetNoise()

                elif(input_string == "showState"):
                    self.showState()

                elif(input_string == "resetFilter"):
                    # The filter re-initializes itself on the next LowState message.
                    self.estimator_node.initialized = False
                    print("Filter will be re-initialized on the next LowState")

                elif input_string == "closeConsole":
                    print("Closing Console")
                    break


            except Exception as e:
                print("Error: ", e)
                print("Invalid Command")
                self.print_all_commands()


    def print_all_commands(self):
        print("\nAvailable keyboard commands:")
        print("help: Display all available messages")
        print("showNoise: Print the current noise standard deviations")
        print("setNoise: Set the noise standard deviations (1 value = isotropic, 3 values = x y z, empty = keep)")
        print("resetNoise: Restore the startup noise")
        print("showState: Print the current estimated state")
        print("resetFilter: Re-initialize the filter on the next LowState message")
        print("closeConsole: Close the console\n")

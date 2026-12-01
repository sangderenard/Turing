# Creature and first-person joystick directions

The first-person walk consumed the raw touch axes directly even when a project's input contract remapped its joystick. The vehicle read the widget's declared bindings but could lose an active direction when another direction drove the same action. The generator now samples the resolved widget's held actions for walking and vehicle controls. Default walking still adds keyboard/gamepad and touch axes before clamping. Vehicle controls retain their strongest-device sample.

The build-free Living Map controller parity test runs the authored generator functions and the extracted first-person consumer. Remapping up and left to strafe-right moves the actor laterally on foot and steers the vehicle by 0.75. Remapping down to jump yields 0.5. Removing the widget leaves keyboard movement working. With 0.5 forward on a gamepad and 0.25 on touch, the default walk still samples 0.75 and the vehicle 0.5.

Newsletter b0c0ef129e5b4a9da1ba0c7beb1b037b identifies Creature generator decomposition ticket 23317ecf. This slice requires no compiler, page build, or archive mutation.

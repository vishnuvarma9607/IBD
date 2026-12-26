"""Automotive Engineering Seed Knowledge Base for IBD.

Covers all 6 required automotive engineering domains using Markdown, JSON, and Plain Text
documents ingested through KnowledgeIngestionEngine with explicit source references.
"""

from __future__ import annotations

from typing import Any

from .ingestion import IngestionReport, KnowledgeIngestionEngine

AUTOMOTIVE_MARKDOWN_DOC = """# Engine and Powertrain
## Internal Combustion Engine
- Internal Combustion Engine is a Propulsion System.
- Internal Combustion Engine consists of Engine Block, Cylinder Head, Pistons, Crankshaft, Camshaft, and Fuel Injectors.
- Fuel Injector delivers atomized fuel to Combustion Chamber.
- Ignition Coil ignites Air-Fuel Mixture.
- Combustion Chamber transforms Chemical Energy into Mechanical Torque.
- Pistons transfers reciprocating force to Crankshaft.
- Crankshaft transfers rotational torque to Transmission.
- Turbocharger compresses Intake Air.
- Turbocharger increases Engine Volumetric Efficiency.
- Transmission is connected to Differential.
- Differential transfers Drive Torque to Drive Wheels.
- Engine Knock is caused by Pre-ignition, Low Octane Fuel, or Excessive Cylinder Temperature.
- Internal Combustion Engine typically operates at 800 to 6500 rpm.

# Cooling and Lubrication
## Thermal Management and Oil Circuit
- Cooling System consists of Radiator, Water Pump, Thermostat, Cooling Fan, and Engine Coolant.
- Radiator is mounted in Front Engine Bay.
- Water Pump pressurizes Engine Coolant.
- Water Pump circulates Engine Coolant to Engine Block.
- Engine Coolant cools Engine Block and Cylinder Head.
- Thermostat regulates Coolant Flow.
- Cooling Fan increases Airflow across Radiator.
- Engine Overheating is caused by Coolant Leak, Thermostat Failure, or Faulty Water Pump.
- Engine Coolant typically operates at 88 to 105 degC.
- Lubrication System consists of Oil Pump, Oil Filter, Oil Sump, and Engine Oil.
- Oil Pump pressurizes Engine Oil.
- Oil Filter filters Engine Oil.
- Engine Oil lubricates Pistons, Crankshaft Bearings, and Camshaft.
- Engine Oil typically operates at 2.5 to 5.0 bar.

# Braking Systems
## Hydraulic and Anti-Lock Braking
- Hydraulic Braking System consists of Brake Pedal, Master Cylinder, Brake Lines, Brake Caliper, Brake Pads, and Brake Rotor.
- Master Cylinder pressurizes Brake Fluid.
- Brake Fluid actuates Brake Caliper.
- Brake Caliper actuates Brake Pads.
- Brake Pads engages Brake Rotor.
- Brake Pads transforms Kinetic Energy into Thermal Energy.
- Brake Fade is caused by Overheated Brake Pads or Boiling Brake Fluid.
- Anti-lock Braking System is a Safety Control System.
- Anti-lock Braking System consists of ABS Module, Wheel Speed Sensors, and Hydraulic Modulator.
- Wheel Speed Sensor monitors Wheel Rotational Speed.
- ABS Module prevents Wheel Lockup.
- ABS Module relies on Wheel Speed Sensors.
- Hydraulic Braking System typically operates at 80 to 120 bar.
"""

AUTOMOTIVE_TEXT_DOC = """Steering and Suspension Systems.
Rack-and-Pinion Steering System consists of Steering Wheel, Steering Column, Steering Rack, Pinion Gear, and Tie Rods.
Electric Power Steering Motor assists Steering Column.
Steering Torque Sensor monitors Steering Wheel.
Rack-and-Pinion Steering System is located in Front Chassis Subframe.
Suspension System consists of MacPherson Strut, Shock Absorber, Coil Spring, Control Arm, and Sway Bar.
Coil Spring supports Vehicle Curb Weight.
Shock Absorber damps Suspension Oscillation.
Sway Bar reduces Body Roll.
Steering Vibration is caused by Unbalanced Wheels, Worn Tie Rods, or Misaligned Suspension.

Electrical Systems.
Vehicle Electrical System consists of 12V Lead-Acid Battery, Alternator, Starter Motor, Voltage Regulator, Engine Control Unit, CAN Bus, and Wiring Harness.
Alternator is mounted in Engine Bay.
Alternator charges 12V Lead-Acid Battery.
Alternator typically operates at 13.8 to 14.4 V.
Voltage Regulator regulates Alternator Output Voltage.
12V Lead-Acid Battery supplies starting current to Starter Motor.
Starter Motor cranks Internal Combustion Engine.
Engine Control Unit monitors Crankshaft Position Sensor, Mass Airflow Sensor, and Oxygen Sensor.
Engine Control Unit communicates with ABS Module via CAN Bus.
CAN Bus is located in Vehicle Electrical Architecture.
Electrical Brownout is caused by Faulty Alternator, Corroded Battery Terminals, or Failing Voltage Regulator.
"""

AUTOMOTIVE_JSON_DOC: dict[str, Any] = {
    "title": "Electric Vehicle Systems",
    "domain": "Electric Vehicle Systems",
    "source": "ISO_26262_EV_Powertrain_Handbook",
    "entities": [
        {
            "name": "Electric Vehicle Powertrain",
            "category": "System",
            "aliases": ["EV Powertrain", "EV Drivetrain"],
            "description": "High-voltage electric propulsion and energy storage architecture",
        },
        {
            "name": "Lithium-Ion Traction Battery Pack",
            "category": "Component",
            "aliases": ["EV Battery", "Traction Battery", "HV Battery Pack"],
            "description": "High-voltage electrochemical energy storage pack (400V/800V)",
        },
        {
            "name": "Battery Management System",
            "category": "Component",
            "aliases": ["BMS"],
            "description": "Electronic controller monitoring cell voltages, temperatures, and SoC",
        },
        {
            "name": "Traction Inverter",
            "category": "Component",
            "aliases": ["DC-AC Inverter", "Motor Inverter"],
            "description": "Power electronics unit converting DC traction voltage to 3-phase AC",
        },
        {
            "name": "Permanent Magnet Synchronous Motor",
            "category": "Component",
            "aliases": ["PMSM", "EV Traction Motor"],
            "description": "High-efficiency electric drive motor generating propulsion torque",
        },
        {
            "name": "Regenerative Braking System",
            "category": "System",
            "aliases": ["Regen Braking"],
            "description": "Kinetic energy recovery braking subsystem",
        },
        {
            "name": "On-Board Charger",
            "category": "Component",
            "aliases": ["OBC"],
            "description": "AC-to-DC power converter for grid charging of the traction battery",
        },
        {
            "name": "DC-DC Converter",
            "category": "Component",
            "aliases": ["HV-to-LV Converter"],
            "description": "Steps down 400V/800V traction DC to 12V auxiliary bus",
        },
    ],
    "facts": [
        "Electric Vehicle Powertrain consists of Lithium-Ion Traction Battery Pack, Battery Management System, Traction Inverter, Permanent Magnet Synchronous Motor, On-Board Charger, and DC-DC Converter.",
        "Lithium-Ion Traction Battery Pack is mounted in Underbody Chassis Floor.",
        "Lithium-Ion Traction Battery Pack stores High-Voltage Electrical Energy.",
        "Lithium-Ion Traction Battery Pack typically operates at 400 to 800 V.",
        "Battery Management System monitors Cell Voltage, Cell Temperature, and State of Charge.",
        "Battery Management System prevents Thermal Runaway.",
        "Traction Inverter converts High-Voltage DC Power into Three-Phase AC Power.",
        "Traction Inverter supplies Three-Phase AC Power to Permanent Magnet Synchronous Motor.",
        "Permanent Magnet Synchronous Motor produces Instantaneous Drive Torque.",
        "Regenerative Braking System converts Vehicle Kinetic Energy into Electrical Energy.",
        "Regenerative Braking System charges Lithium-Ion Traction Battery Pack.",
        "On-Board Charger charges Lithium-Ion Traction Battery Pack.",
        "DC-DC Converter supplies 12V DC Power to 12V Lead-Acid Battery.",
        "Battery Thermal Management Loop cools Lithium-Ion Traction Battery Pack and Traction Inverter.",
        "EV Range Reduction is caused by Cold Ambient Temperature, High Aerodynamic Drag, or Aggressive Acceleration.",
    ],
}


def load_automotive_knowledge_base(engine: KnowledgeIngestionEngine) -> list[IngestionReport]:
    """Ingest all 6 automotive engineering domains through KnowledgeIngestionEngine."""
    reports = [
        engine.ingest(
            AUTOMOTIVE_MARKDOWN_DOC,
            fmt="markdown",
            source_name="SAE_Automotive_Systems_Manual.md",
            default_category="Automotive",
        ),
        engine.ingest(
            AUTOMOTIVE_TEXT_DOC,
            fmt="text",
            source_name="Bosch_Chassis_and_Electrical_Guide.txt",
            default_category="Automotive",
        ),
        engine.ingest(
            AUTOMOTIVE_JSON_DOC,
            fmt="json",
            source_name="ISO_26262_EV_Powertrain_Handbook.json",
            default_category="Automotive",
        ),
    ]
    return reports

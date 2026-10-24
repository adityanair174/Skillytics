"""Skillytics ground rig: record a match as segments and upload them to S3 while recording.

Runs on the Raspberry Pi at the ground. Needs the standard library only, plus boto3 for the
uplink and picamera2 (from apt) for recording. See ../README.md.
"""

__version__ = "0.1.0"

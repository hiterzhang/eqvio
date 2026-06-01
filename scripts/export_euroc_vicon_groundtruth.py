#!/usr/bin/env python3

import argparse
import csv


def convert(raw_csv, output_csv):
    with open(raw_csv, newline="") as fin, open(output_csv, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["time", "px", "py", "pz", "qw", "qx", "qy", "qz"])

        for row in reader:
            writer.writerow(
                [
                    float(row["field.header.stamp"]) * 1e-9,
                    row["field.transform.translation.x"],
                    row["field.transform.translation.y"],
                    row["field.transform.translation.z"],
                    row["field.transform.rotation.w"],
                    row["field.transform.rotation.x"],
                    row["field.transform.rotation.y"],
                    row["field.transform.rotation.z"],
                ]
            )


def main():
    parser = argparse.ArgumentParser(description="Convert EuRoC Vicon rostopic CSV to EqVIO evaluation CSV.")
    parser.add_argument("raw_csv", help="CSV produced by rostopic echo -p /vicon/firefly_sbx/firefly_sbx.")
    parser.add_argument("output_csv", help="Output CSV with columns time, px, py, pz, qw, qx, qy, qz.")
    args = parser.parse_args()
    convert(args.raw_csv, args.output_csv)
    print(args.output_csv)


if __name__ == "__main__":
    main()

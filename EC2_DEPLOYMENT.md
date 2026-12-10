# EC2 Docker Compose deployment

This is the lowest-service-count AWS option for the current app: one EC2 instance running the API and Streamlit through Docker Compose. It uses local SQLite and Docker volumes on the instance's EBS root disk. It does not provision an ALB, ECS/Fargate, ECR, S3, DynamoDB, Secrets Manager, or CloudWatch.

## Check Free Tier eligibility first

In the AWS Billing console, check the account plan, Free Tier offers, and remaining EC2/EBS usage before launching anything. The Free account plan is only for eligible new customers and ends after six months or when credits run out. Instance eligibility differs by account creation date: older accounts generally need an eligible `t3.micro`/`t2.micro` and to still be in their first 12 months; newer accounts may see `t3.small` as eligible. Select only an instance that the console marks eligible for *your* account. [AWS account plans](https://docs.aws.amazon.com/us_en/awsaccountbilling/latest/aboutv2/free-tier-plans.html) · [EC2 Free Tier details](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html)

AWS Free Tier allowances are not a hard spend limit. A public IPv4 address can also be billed outside its applicable allowance. If the console does not show active EC2 and EBS Free Tier coverage, stop here and keep using local Docker Compose instead. [Public IPv4 pricing](https://aws.amazon.com/vpc/pricing/)

## Launch the instance

In EC2, launch an Ubuntu 24.04 LTS, 64-bit x86 instance in your chosen region.

- Choose an instance type shown as Free Tier eligible for your account. `t3.micro` has 1 GiB RAM; `t3.small` has 2 GiB but is not eligible for every account.
- Set the root EBS volume to `gp3`, 20 GiB. Keep it within the Free Tier allowance shown in Billing.
- Enable a public IPv4 address only if needed for SSH. The app itself will not be exposed on public ports; you will connect through an SSH tunnel.
- Create a security group with **only SSH (TCP 22) from My IP**. Do not open ports 8000 or 8501 to the internet.
- Create or select an SSH key pair and save the private key securely.
- Do not attach an IAM role; this version does not call AWS APIs.

This small instance is for a personal demo. Runs use remote model APIs, but Python and the UI share the instance's memory. A `t3.micro` may need swap and will run more slowly.

## Install Docker on Ubuntu

Install Docker Engine and its Compose plugin using Docker's Ubuntu instructions: [Docker Engine installation](https://docs.docker.com/engine/install/ubuntu/). Then start Docker, allow the Ubuntu user to run it, and reconnect the SSH session:

```bash
sudo usermod -aG docker ubuntu
sudo systemctl enable --now docker
exit
```

For a `t3.micro`, add 2 GiB of swap to reduce out-of-memory failures while building the image:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

Swap uses the instance's EBS disk. It does not add a separate AWS service, but it does use the disk allowance.

## Copy the app and start it

This workspace has not been pushed to a Git remote yet. Push it to a private GitHub repository first, or securely transfer the project files to the instance. Never transfer `.env`, `.venv`, `.cache`, or the local `outputs/` directory. For a repository that is already on GitHub:

```bash
git clone <your-repository-url> related-work
cd related-work
cp .env.example .env
nano .env
chmod 600 .env
docker compose up -d --build
docker compose ps
```

Set `API_TOKEN`, `WRITER_MODEL`, and your model-provider key in `.env`. The Compose file builds the shared image once, stores SQLite and outputs in named Docker volumes, and restarts the containers after an instance reboot. Model-provider API usage is separate from AWS and may cost money.

## Open Streamlit through SSH

On your Windows computer, open a PowerShell terminal and keep this SSH tunnel running:

```powershell
ssh -i "$env:USERPROFILE\Downloads\your-key.pem" -N -L 8501:127.0.0.1:8501 ubuntu@<EC2-public-ip>
```

Then open [http://localhost:8501](http://localhost:8501). The tunnel encrypts the connection. The API is private to the Compose network and loopback; Streamlit calls it internally. The downloads match this project's current outputs: `report.md`, `references.bib`, and `papers.json`.

Useful instance commands:

```bash
docker compose logs -f api
docker compose ps
docker compose down
```

`docker compose down` stops the containers but leaves the EC2 instance running. Stop the EC2 instance in the console when finished, and check that the EBS volume and public IP remain within your Free Tier allowance. Terminating the instance can delete the local SQLite database and downloaded outputs.

This app runs jobs in the API process. Rebooting or replacing the instance during a run marks that run failed; start it again when the app is back up.

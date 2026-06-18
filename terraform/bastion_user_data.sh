#!/bin/bash
exec > >(tee /var/log/bastion-user-data.log|logger -t bastion-user-data -s 2>/dev/console) 2>&1
echo "Injecting SSH key for ubuntu + ec2-user"

PUBKEY="${authorized_key}"

for USER_HOME in /home/ubuntu /home/ec2-user; do
  if [ -d "$USER_HOME" ]; then
    USER_NAME=$(basename "$USER_HOME")
    mkdir -p "$USER_HOME/.ssh"
    echo "$PUBKEY" >> "$USER_HOME/.ssh/authorized_keys"
    chmod 700 "$USER_HOME/.ssh"
    chmod 600 "$USER_HOME/.ssh/authorized_keys"
    chown -R "$USER_NAME:$USER_NAME" "$USER_HOME/.ssh"
    echo "Authorized key added for $USER_NAME"
  fi
done

echo "Bastion user_data finished"
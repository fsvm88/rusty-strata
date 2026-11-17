//! `idle-watch <timeout-seconds> <idle-cmd> <active-cmd>`: connects to the Wayland compositor, asks for an
//! `ext-idle-notify-v1` input-idle notification after `timeout-seconds` without keyboard or pointer input, and runs
//! `idle-cmd` when it fires and `active-cmd` when input resumes. The commands run through `sh -c`; the watcher runs
//! `active-cmd` once at start (the user is at the desktop). Meant for `scripts/vram-opportunistic.sh idle|active`.

use std::process::Command;
use wayland_client::{
    Connection, Dispatch, QueueHandle,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{wl_registry, wl_seat},
};
use wayland_protocols::ext::idle_notify::v1::client::{
    ext_idle_notification_v1::{self, ExtIdleNotificationV1},
    ext_idle_notifier_v1::ExtIdleNotifierV1,
};

struct State {
    idle_cmd: String,
    active_cmd: String,
}

fn run(cmd: &str) {
    match Command::new("sh").arg("-c").arg(cmd).status() {
        Ok(s) if s.success() => {}
        Ok(s) => eprintln!("idle-watch: `{cmd}` exited with {s}"),
        Err(e) => eprintln!("idle-watch: cannot run `{cmd}`: {e}"),
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(_: &mut Self, _: &wl_seat::WlSeat, _: wl_seat::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<ExtIdleNotifierV1, ()> for State {
    fn event(
        _: &mut Self,
        _: &ExtIdleNotifierV1,
        _: <ExtIdleNotifierV1 as wayland_client::Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<ExtIdleNotificationV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_idle_notification_v1::Event::Idled => {
                eprintln!("idle-watch: idle");
                run(&state.idle_cmd);
            }
            ext_idle_notification_v1::Event::Resumed => {
                eprintln!("idle-watch: active");
                run(&state.active_cmd);
            }
            _ => {}
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [secs, idle_cmd, active_cmd] = args.as_slice() else {
        eprintln!("usage: idle-watch <timeout-seconds> <idle-cmd> <active-cmd>");
        std::process::exit(2);
    };
    let Ok(secs) = secs.parse::<u32>() else {
        eprintln!("idle-watch: timeout must be a number of seconds, got `{secs}`");
        std::process::exit(2);
    };
    let conn = Connection::connect_to_env().unwrap_or_else(|e| {
        eprintln!("idle-watch: no Wayland connection: {e}");
        std::process::exit(1);
    });
    let (globals, mut queue) = registry_queue_init::<State>(&conn).unwrap_or_else(|e| {
        eprintln!("idle-watch: registry: {e}");
        std::process::exit(1);
    });
    let qh = queue.handle();
    let seat: wl_seat::WlSeat = globals.bind(&qh, 1..=1, ()).unwrap_or_else(|e| {
        eprintln!("idle-watch: no wl_seat: {e}");
        std::process::exit(1);
    });
    let notifier: ExtIdleNotifierV1 = globals.bind(&qh, 1..=2, ()).unwrap_or_else(|e| {
        eprintln!("idle-watch: the compositor has no ext-idle-notify-v1: {e}");
        std::process::exit(1);
    });
    // input idle (keyboard, pointer), not "idle inhibited by a video player": the cap follows the user's hands
    let _notification = notifier.get_input_idle_notification(secs.saturating_mul(1000), &seat, &qh, ());
    let mut state = State { idle_cmd: idle_cmd.clone(), active_cmd: active_cmd.clone() };
    run(&state.active_cmd);
    loop {
        if let Err(e) = queue.blocking_dispatch(&mut state) {
            eprintln!("idle-watch: lost the Wayland connection: {e}");
            std::process::exit(1);
        }
    }
}

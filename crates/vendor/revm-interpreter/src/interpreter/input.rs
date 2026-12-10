use crate::{interpreter_types::InputsTr, AlignedAddress, CallInput};
use primitives::{Address, U256};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Inputs for the interpreter that are used for execution of the call.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InputsImpl {
    /// Storage of this account address is being used.
    pub target_address: AlignedAddress,
    /// Address of the bytecode that is being executed. This field is not used inside Interpreter but it is used
    /// by dependent projects that would need to know the address of the bytecode.
    pub bytecode_address: Option<AlignedAddress>,
    /// Address of the caller of the call.
    pub caller_address: AlignedAddress,
    /// Input data for the call.
    pub input: CallInput,
    /// Value of the call.
    pub call_value: U256,
}

impl InputsTr for InputsImpl {
    fn target_address(&self) -> Address {
        self.target_address.0
    }

    fn target_address_ref(&self) -> &Address {
        &self.target_address.0
    }

    fn caller_address(&self) -> Address {
        self.caller_address.0
    }

    fn bytecode_address(&self) -> Option<&Address> {
        self.bytecode_address.as_ref().map(|address| &address.0)
    }

    fn input(&self) -> &CallInput {
        &self.input
    }

    fn call_value(&self) -> U256 {
        self.call_value
    }
}

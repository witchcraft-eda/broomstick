//! Serde `Serialize` / `Deserialize` support for [`super::MultiTaylorModel`].
#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeStruct;

use crate::{EnclosureScalar, Interval, kernel as k};

use super::{MultiTaylorModel, monomial_count};

impl<F, const D: usize, const ORD: usize> serde::Serialize for MultiTaylorModel<F, D, ORD>
where
    F: EnclosureScalar + serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("MultiTaylorModel", 2)?;
        state.serialize_field("coeffs", &self.coeffs)?;
        state.serialize_field("remainder", &self.remainder)?;
        state.end()
    }
}

impl<'de, F, const D: usize, const ORD: usize> serde::Deserialize<'de>
    for MultiTaylorModel<F, D, ORD>
where
    F: EnclosureScalar + serde::Deserialize<'de>,
{
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        enum Field {
            Coeffs,
            Remainder,
        }

        impl<'de> serde::Deserialize<'de> for Field {
            fn deserialize<D2: serde::Deserializer<'de>>(
                deserializer: D2,
            ) -> Result<Self, D2::Error> {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("`coeffs` or `remainder`")
                    }

                    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Field, E> {
                        match value {
                            "coeffs" => Ok(Field::Coeffs),
                            "remainder" => Ok(Field::Remainder),
                            _ => Err(serde::de::Error::unknown_field(
                                value,
                                &["coeffs", "remainder"],
                            )),
                        }
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct MtmVisitor<T, const DIM: usize, const ORDER: usize>(PhantomData<T>);

        impl<'de, T, const DIM: usize, const ORDER: usize> Visitor<'de> for MtmVisitor<T, DIM, ORDER>
        where
            T: EnclosureScalar + serde::Deserialize<'de>,
        {
            type Value = MultiTaylorModel<T, DIM, ORDER>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct MultiTaylorModel")
            }

            fn visit_map<V: MapAccess<'de>>(self, mut map: V) -> Result<Self::Value, V::Error> {
                let mut coeffs: Option<Vec<T>> = None;
                let mut remainder: Option<Interval<T>> = None;

                while let Some(key) = map.next_key()? {
                    match key {
                        Field::Coeffs => {
                            if coeffs.is_some() {
                                return Err(serde::de::Error::duplicate_field("coeffs"));
                            }
                            coeffs = Some(map.next_value()?);
                        }
                        Field::Remainder => {
                            if remainder.is_some() {
                                return Err(serde::de::Error::duplicate_field("remainder"));
                            }
                            remainder = Some(map.next_value()?);
                        }
                    }
                }

                let coeffs = coeffs.ok_or_else(|| serde::de::Error::missing_field("coeffs"))?;
                let remainder =
                    remainder.ok_or_else(|| serde::de::Error::missing_field("remainder"))?;
                let expected = monomial_count(DIM, ORDER);

                if DIM == 0 || coeffs.len() != expected {
                    return Err(serde::de::Error::custom(
                        "MultiTaylorModel coefficient length does not match C(D + ORD, ORD)",
                    ));
                }

                if coeffs.iter().any(|&c| Interval::point(c).is_err()) {
                    return Err(serde::de::Error::custom(
                        "MultiTaylorModel contains non-finite polynomial coefficient",
                    ));
                }

                let is_constant = coeffs
                    .iter()
                    .skip(1)
                    .all(|&c| k::is_zero(k::Endpoint::from_float(c)));

                Ok(MultiTaylorModel {
                    coeffs,
                    remainder,
                    is_constant,
                })
            }
        }

        deserializer.deserialize_struct(
            "MultiTaylorModel",
            &["coeffs", "remainder"],
            MtmVisitor::<F, D, ORD>(PhantomData),
        )
    }
}
